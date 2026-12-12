/// 顶层源码块，附带在整份脚本中的 1-based 起始行号。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceBlock {
    pub start_line: u32,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum StringQuote {
    Single,
    Double,
    TripleSingle,
    TripleDouble,
}

/// 增量行级/块级切分器：顶层单行语句收到 `\n` 立即产出；多行括号或缩进块完整后再产出。
#[derive(Clone, Debug)]
pub struct BlockSplitter {
    raw_tail: String,
    pending_cr: bool,
    current_chunk: String,
    chunk_start_line: u32,
    next_line_num: u32,
    in_block: bool,
    paren_depth: i32,
    string_mode: Option<StringQuote>,
    string_escape: bool,
    in_comment: bool,
    last_code_char: Option<char>,
}

impl Default for BlockSplitter {
    fn default() -> Self {
        Self {
            raw_tail: String::new(),
            pending_cr: false,
            current_chunk: String::new(),
            chunk_start_line: 1,
            next_line_num: 1,
            in_block: false,
            paren_depth: 0,
            string_mode: None,
            string_escape: false,
            in_comment: false,
            last_code_char: None,
        }
    }
}

impl BlockSplitter {
    pub fn pending_line_count(&self) -> u32 {
        let mut count = 0u32;
        if !self.current_chunk.is_empty() {
            count += self.current_chunk.lines().count() as u32;
        }
        if !self.raw_tail.is_empty() {
            count += 1;
        }
        count
    }

    /// 喂入任意分片并切出所有已就绪的顶层块。
    pub fn push(&mut self, input: &str) -> Vec<SourceBlock> {
        let mut out = Vec::new();
        let mut normalized = String::with_capacity(input.len());
        for ch in input.chars() {
            if self.pending_cr {
                self.pending_cr = false;
                normalized.push('\n');
                if ch == '\n' {
                    continue;
                }
            }
            if ch == '\r' {
                self.pending_cr = true;
            } else {
                normalized.push(ch);
            }
        }

        self.raw_tail.push_str(&normalized);
        while let Some(pos) = self.raw_tail.find('\n') {
            let line = self.raw_tail[..=pos].to_owned();
            self.raw_tail.drain(..=pos);
            self.process_complete_line(&line, &mut out);
        }
        out
    }

    /// 结束流，强制刷出残余块与尾行。
    pub fn finish(&mut self) -> Vec<SourceBlock> {
        let mut out = Vec::new();
        if self.pending_cr {
            self.pending_cr = false;
            self.raw_tail.push('\n');
        }
        while let Some(pos) = self.raw_tail.find('\n') {
            let line = self.raw_tail[..=pos].to_owned();
            self.raw_tail.drain(..=pos);
            self.process_complete_line(&line, &mut out);
        }
        if !self.raw_tail.trim().is_empty() {
            let mut last = std::mem::take(&mut self.raw_tail);
            last.push('\n');
            self.process_complete_line(&last, &mut out);
        } else {
            self.raw_tail.clear();
        }
        self.flush_current(&mut out);
        out
    }

    fn flush_current(&mut self, out: &mut Vec<SourceBlock>) {
        if self.current_chunk.trim().is_empty() {
            self.current_chunk.clear();
            self.reset_block_state();
            return;
        }
        out.push(SourceBlock {
            start_line: self.chunk_start_line,
            source: std::mem::take(&mut self.current_chunk),
        });
        self.reset_block_state();
    }

    fn reset_block_state(&mut self) {
        self.in_block = false;
        self.paren_depth = 0;
        self.string_mode = None;
        self.string_escape = false;
        self.in_comment = false;
        self.last_code_char = None;
    }

    fn process_complete_line(&mut self, line: &str, out: &mut Vec<SourceBlock>) {
        let line_no = self.next_line_num;
        self.next_line_num += 1;

        let trimmed = line.trim();
        let is_blank = trimmed.is_empty();
        let is_pure_comment = trimmed.starts_with('#');
        let starts_col0 = line.chars().next().is_some_and(|c| c != ' ' && c != '\t');

        if self.in_block
            && self.paren_depth == 0
            && self.string_mode.is_none()
            && !is_blank
            && !is_pure_comment
            && starts_col0
            && !is_else_continuation(trimmed)
        {
            self.flush_current(out);
        }

        if self.current_chunk.is_empty() {
            if is_blank || is_pure_comment {
                return;
            }
            self.chunk_start_line = line_no;
            self.last_code_char = None;
        }

        self.scan_line_syntax(line);
        self.current_chunk.push_str(line);

        if self.paren_depth == 0 && self.string_mode.is_none() {
            if self.last_code_char == Some(':') {
                self.in_block = true;
            } else if !self.in_block {
                self.flush_current(out);
            }
        }
    }

    fn scan_line_syntax(&mut self, line: &str) {
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0usize;
        self.in_comment = false;

        while i < chars.len() {
            let ch = chars[i];
            if self.in_comment {
                if ch == '\n' {
                    self.in_comment = false;
                }
                i += 1;
                continue;
            }

            if let Some(mode) = self.string_mode.clone() {
                if self.string_escape {
                    self.string_escape = false;
                    i += 1;
                    continue;
                }
                if ch == '\\' {
                    self.string_escape = true;
                    i += 1;
                    continue;
                }
                match mode {
                    StringQuote::Single if ch == '\'' => {
                        self.string_mode = None;
                        self.last_code_char = Some('\'');
                        i += 1;
                    }
                    StringQuote::Double if ch == '"' => {
                        self.string_mode = None;
                        self.last_code_char = Some('"');
                        i += 1;
                    }
                    StringQuote::TripleSingle
                        if i + 2 < chars.len()
                            && chars[i] == '\''
                            && chars[i + 1] == '\''
                            && chars[i + 2] == '\'' =>
                    {
                        self.string_mode = None;
                        self.last_code_char = Some('\'');
                        i += 3;
                    }
                    StringQuote::TripleDouble
                        if i + 2 < chars.len()
                            && chars[i] == '"'
                            && chars[i + 1] == '"'
                            && chars[i + 2] == '"' =>
                    {
                        self.string_mode = None;
                        self.last_code_char = Some('"');
                        i += 3;
                    }
                    _ => i += 1,
                }
                continue;
            }

            match ch {
                '#' => {
                    self.in_comment = true;
                    i += 1;
                }
                '\'' => {
                    if i + 2 < chars.len() && chars[i + 1] == '\'' && chars[i + 2] == '\'' {
                        self.string_mode = Some(StringQuote::TripleSingle);
                        i += 3;
                    } else {
                        self.string_mode = Some(StringQuote::Single);
                        i += 1;
                    }
                }
                '"' => {
                    if i + 2 < chars.len() && chars[i + 1] == '"' && chars[i + 2] == '"' {
                        self.string_mode = Some(StringQuote::TripleDouble);
                        i += 3;
                    } else {
                        self.string_mode = Some(StringQuote::Double);
                        i += 1;
                    }
                }
                '(' | '[' | '{' => {
                    self.paren_depth += 1;
                    self.last_code_char = Some(ch);
                    i += 1;
                }
                ')' | ']' | '}' => {
                    if self.paren_depth > 0 {
                        self.paren_depth -= 1;
                    }
                    self.last_code_char = Some(ch);
                    i += 1;
                }
                ' ' | '\t' | '\n' => i += 1,
                _ => {
                    self.last_code_char = Some(ch);
                    i += 1;
                }
            }
        }
    }
}

fn is_else_continuation(trimmed: &str) -> bool {
    trimmed == "else:"
        || trimmed.starts_with("else:")
        || trimmed.starts_with("else ")
        || trimmed.starts_with("elif ")
        || trimmed.starts_with("elif(")
}
