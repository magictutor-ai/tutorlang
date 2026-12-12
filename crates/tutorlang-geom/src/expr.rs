use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Compare(Comparison),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Comparison {
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
}

impl Comparison {
    fn eval(self, left: f64, right: f64) -> bool {
        match self {
            Self::Less => left < right,
            Self::LessEqual => left <= right,
            Self::Greater => left > right,
            Self::GreaterEqual => left >= right,
            Self::Equal => left == right,
            Self::NotEqual => left != right,
        }
    }
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_digit() || ch == '.' {
            let start = i;
            let mut seen_dot = ch == '.';
            i += 1;
            while i < chars.len() {
                let c = chars[i];
                if c.is_ascii_digit() {
                    i += 1;
                } else if c == '.' && !seen_dot {
                    seen_dot = true;
                    i += 1;
                } else if c == 'e' || c == 'E' {
                    i += 1;
                    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            let s: String = chars[start..i].iter().collect();
            let v: f64 = s.parse().map_err(|_| format!("invalid number `{s}`"))?;
            out.push(Token::Num(v));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            out.push(Token::Ident(ident));
            continue;
        }
        match ch {
            '+' => out.push(Token::Plus),
            '-' => out.push(Token::Minus),
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    i += 1;
                    out.push(Token::Caret);
                } else {
                    out.push(Token::Star);
                }
            }
            '/' => out.push(Token::Slash),
            '^' => out.push(Token::Caret),
            '(' => out.push(Token::LParen),
            ')' => out.push(Token::RParen),
            ',' => out.push(Token::Comma),
            '<' | '>' | '=' | '!' | '≤' | '≥' | '≠' => {
                let equals = chars.get(i + 1) == Some(&'=');
                let compare = match (ch, equals) {
                    ('<', false) => Comparison::Less,
                    ('<', true) | ('≤', _) => Comparison::LessEqual,
                    ('>', false) => Comparison::Greater,
                    ('>', true) | ('≥', _) => Comparison::GreaterEqual,
                    ('=', _) => Comparison::Equal,
                    ('!', true) | ('≠', _) => Comparison::NotEqual,
                    _ => return Err(format!("unexpected character `{ch}`")),
                };
                i += usize::from(equals);
                out.push(Token::Compare(compare));
            }
            _ => return Err(format!("unexpected character `{ch}`")),
        }
        i += 1;
    }
    Ok(out)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    vars: &'a HashMap<String, f64>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn parse_complete(&mut self) -> Result<f64, String> {
        let value = self.parse_relation()?;
        if self.pos < self.tokens.len() {
            return Err("unexpected trailing tokens".to_owned());
        }
        Ok(value)
    }

    fn parse_relation(&mut self) -> Result<f64, String> {
        let mut left = self.parse_add()?;
        let mut result = None;
        while let Some(&Token::Compare(compare)) = self.peek() {
            self.pos += 1;
            let right = self.parse_add()?;
            result = Some(result.unwrap_or(true) && compare.eval(left, right));
            left = right;
        }
        Ok(result.map_or(left, |value| if value { 1.0 } else { 0.0 }))
    }

    /// 按括号配对读取一个分支，延迟到条件选中时再求值。
    fn conditional_branch(&mut self) -> Result<&'a [Token], String> {
        let start = self.pos;
        let mut depth = 0;
        while let Some(token) = self.peek() {
            match token {
                Token::LParen => depth += 1,
                Token::RParen | Token::Comma if depth == 0 => break,
                Token::RParen => depth -= 1,
                _ => {}
            }
            self.pos += 1;
        }
        if start == self.pos || depth != 0 {
            return Err("expected a complete If branch".to_owned());
        }
        Ok(&self.tokens[start..self.pos])
    }

    fn parse_if(&mut self) -> Result<f64, String> {
        let condition = self.parse_relation()?;
        if !matches!(self.peek(), Some(Token::Comma)) {
            return Err("If requires a condition and a true branch".to_owned());
        }
        self.pos += 1;
        let when_true = self.conditional_branch()?;
        let when_false = if matches!(self.peek(), Some(Token::Comma)) {
            self.pos += 1;
            Some(self.conditional_branch()?)
        } else {
            None
        };
        if !matches!(self.peek(), Some(Token::RParen)) {
            return Err("expected closing parenthesis after If".to_owned());
        }
        self.pos += 1;
        let chosen = if condition.is_nan() {
            None
        } else if condition != 0.0 {
            Some(when_true)
        } else {
            when_false
        };
        chosen.map_or(Ok(f64::NAN), |tokens| {
            Parser {
                tokens,
                pos: 0,
                vars: self.vars,
            }
            .parse_complete()
        })
    }

    fn parse_add(&mut self) -> Result<f64, String> {
        let mut val = self.parse_mul()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.pos += 1;
                    val += self.parse_mul()?;
                }
                Token::Minus => {
                    self.pos += 1;
                    val -= self.parse_mul()?;
                }
                _ => break,
            }
        }
        Ok(val)
    }

    fn parse_mul(&mut self) -> Result<f64, String> {
        let mut val = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.pos += 1;
                    val *= self.parse_unary()?;
                }
                Some(Token::Slash) => {
                    self.pos += 1;
                    val /= self.parse_unary()?;
                }
                // 隐式乘法支持：`2x`、`2(x+1)`
                Some(Token::Ident(_)) | Some(Token::LParen) => {
                    val *= self.parse_unary()?;
                }
                _ => break,
            }
        }
        Ok(val)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<f64, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.pos += 1;
            let exp = self.parse_unary()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(Token::Num(v)) => {
                self.pos += 1;
                Ok(v)
            }
            Some(Token::LParen) => {
                self.pos += 1;
                let inner = self.parse_relation()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err("missing closing `)`".to_owned());
                }
                self.pos += 1;
                Ok(inner)
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    if name.eq_ignore_ascii_case("if") {
                        return self.parse_if();
                    }
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_relation()?);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        return Err(format!("missing `)` after call `{name}`"));
                    }
                    self.pos += 1;
                    eval_builtin_fn(&name, &args)
                } else {
                    match name.as_str() {
                        "pi" | "PI" => Ok(std::f64::consts::PI),
                        "tau" | "TAU" => Ok(std::f64::consts::TAU),
                        "e" | "E" => Ok(std::f64::consts::E),
                        _ => self
                            .vars
                            .get(&name)
                            .copied()
                            .ok_or_else(|| format!("unknown identifier `{name}`")),
                    }
                }
            }
            other => Err(format!("unexpected token `{other:?}`")),
        }
    }
}

/// `exprel(x) = x / (1 - exp(-x))` 的奇点平滑实现（避免 `x -> 0` 除零，供离子通道门控等方程安全调用）。
#[inline]
fn eval_exprel(x: f64) -> f64 {
    if x.abs() < 1e-5 {
        1.0 / (1.0 - 0.5 * x + (x * x) / 6.0)
    } else {
        x / (1.0 - (-x).exp())
    }
}

fn eval_builtin_fn(name: &str, args: &[f64]) -> Result<f64, String> {
    let one = || -> Result<f64, String> {
        args.first()
            .copied()
            .ok_or_else(|| format!("{name} requires 1 arg"))
    };
    Ok(match name {
        "sin" => one()?.sin(),
        "cos" => one()?.cos(),
        "tan" => one()?.tan(),
        "asin" => one()?.asin(),
        "acos" => one()?.acos(),
        "atan" => one()?.atan(),
        "sinh" => one()?.sinh(),
        "cosh" => one()?.cosh(),
        "tanh" => one()?.tanh(),
        "atan2" => {
            if args.len() < 2 {
                return Err("atan2 requires 2 args".to_owned());
            }
            args[0].atan2(args[1])
        }
        "sqrt" => one()?.sqrt(),
        "abs" => one()?.abs(),
        "exp" => one()?.exp(),
        "exprel" => eval_exprel(one()?),
        "ln" => one()?.ln(),
        "log" | "log10" => one()?.log10(),
        "floor" => one()?.floor(),
        "ceil" => one()?.ceil(),
        "sign" => {
            let v = one()?;
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "pow" => {
            if args.len() < 2 {
                return Err("pow requires 2 args".to_owned());
            }
            args[0].powf(args[1])
        }
        "clamp" => {
            if args.len() < 3 {
                return Err("clamp requires 3 args".to_owned());
            }
            let lo = args[1].min(args[2]);
            let hi = args[1].max(args[2]);
            args[0].clamp(lo, hi)
        }
        "min" => args.iter().copied().fold(f64::INFINITY, f64::min),
        "max" => args.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        _ => return Err(format!("unknown math function `{name}`")),
    })
}

#[derive(Clone, Copy, Debug)]
enum Op {
    PushConst(f64),
    LoadVar(usize),
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Cmp(Comparison),
    /// 弹出条件值；若为 `0.0` 或 `NaN` 则跳转到目标指令下标。
    JumpIfFalse(usize),
    /// 无条件跳转到目标指令下标。
    Jump(usize),
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Atan2,
    Sqrt,
    Abs,
    Exp,
    Exprel,
    Ln,
    Log10,
    Floor,
    Ceil,
    Sign,
    Min,
    Max,
    Clamp,
}

/// 扁平栈式字节码数学表达式（一次编译，按数组槽位零堆分配高速求值，支撑实时 ODE 演化核）。
#[derive(Clone, Debug)]
pub struct CompiledExpr {
    ops: Vec<Op>,
}

struct BytecodeCompiler<'a> {
    tokens: &'a [Token],
    pos: usize,
    var_names: &'a [&'a str],
    ops: Vec<Op>,
}

impl<'a> BytecodeCompiler<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn compile_complete(&mut self) -> Result<(), String> {
        self.compile_relation()?;
        if self.pos < self.tokens.len() {
            return Err("unexpected trailing tokens".to_owned());
        }
        Ok(())
    }

    fn compile_relation(&mut self) -> Result<(), String> {
        self.compile_add()?;
        let mut chain_count = 0usize;
        while let Some(&Token::Compare(cmp)) = self.peek() {
            self.pos += 1;
            if chain_count == 0 {
                self.compile_add()?;
                self.ops.push(Op::Cmp(cmp));
            } else {
                return Err("chained comparisons are not supported in compiled ODE expressions; use nested if(...)".to_owned());
            }
            chain_count += 1;
        }
        Ok(())
    }

    fn compile_if(&mut self) -> Result<(), String> {
        self.compile_relation()?;
        if !matches!(self.peek(), Some(Token::Comma)) {
            return Err("if requires (cond, when_true, when_false)".to_owned());
        }
        self.pos += 1;
        let jmp_false_idx = self.ops.len();
        self.ops.push(Op::JumpIfFalse(0));

        self.compile_relation()?;
        let jmp_end_idx = self.ops.len();
        self.ops.push(Op::Jump(0));

        let else_start = self.ops.len();
        self.ops[jmp_false_idx] = Op::JumpIfFalse(else_start);

        if matches!(self.peek(), Some(Token::Comma)) {
            self.pos += 1;
            self.compile_relation()?;
        } else {
            self.ops.push(Op::PushConst(f64::NAN));
        }

        if !matches!(self.peek(), Some(Token::RParen)) {
            return Err("expected closing `)` after if(...)".to_owned());
        }
        self.pos += 1;
        let end_idx = self.ops.len();
        self.ops[jmp_end_idx] = Op::Jump(end_idx);
        Ok(())
    }

    fn compile_add(&mut self) -> Result<(), String> {
        self.compile_mul()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.pos += 1;
                    self.compile_mul()?;
                    self.ops.push(Op::Add);
                }
                Token::Minus => {
                    self.pos += 1;
                    self.compile_mul()?;
                    self.ops.push(Op::Sub);
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn compile_mul(&mut self) -> Result<(), String> {
        self.compile_unary()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.pos += 1;
                    self.compile_unary()?;
                    self.ops.push(Op::Mul);
                }
                Some(Token::Slash) => {
                    self.pos += 1;
                    self.compile_unary()?;
                    self.ops.push(Op::Div);
                }
                Some(Token::Ident(_)) | Some(Token::LParen) => {
                    self.compile_unary()?;
                    self.ops.push(Op::Mul);
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn compile_unary(&mut self) -> Result<(), String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.pos += 1;
                self.compile_unary()
            }
            Some(Token::Minus) => {
                self.pos += 1;
                self.compile_unary()?;
                self.ops.push(Op::Neg);
                Ok(())
            }
            _ => self.compile_pow(),
        }
    }

    fn compile_pow(&mut self) -> Result<(), String> {
        self.compile_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.pos += 1;
            self.compile_unary()?;
            self.ops.push(Op::Pow);
        }
        Ok(())
    }

    fn compile_primary(&mut self) -> Result<(), String> {
        match self.peek().cloned() {
            Some(Token::Num(v)) => {
                self.pos += 1;
                self.ops.push(Op::PushConst(v));
                Ok(())
            }
            Some(Token::LParen) => {
                self.pos += 1;
                self.compile_relation()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err("missing closing `)`".to_owned());
                }
                self.pos += 1;
                Ok(())
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    if name.eq_ignore_ascii_case("if") {
                        return self.compile_if();
                    }
                    let mut argc = 0usize;
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            self.compile_relation()?;
                            argc += 1;
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        return Err(format!("missing `)` after call `{name}`"));
                    }
                    self.pos += 1;
                    self.emit_builtin(&name, argc)
                } else {
                    match name.as_str() {
                        "pi" | "PI" => {
                            self.ops.push(Op::PushConst(std::f64::consts::PI));
                            Ok(())
                        }
                        "tau" | "TAU" => {
                            self.ops.push(Op::PushConst(std::f64::consts::TAU));
                            Ok(())
                        }
                        "e" | "E" => {
                            self.ops.push(Op::PushConst(std::f64::consts::E));
                            Ok(())
                        }
                        _ => {
                            if let Some(idx) = self.var_names.iter().position(|&v| v == name) {
                                self.ops.push(Op::LoadVar(idx));
                                Ok(())
                            } else {
                                let avail = self.var_names.join(", ");
                                Err(format!(
                                    "未知标识符 `{name}`（当前作用域可用变量：[{avail}]）"
                                ))
                            }
                        }
                    }
                }
            }
            other => Err(format!("unexpected token `{other:?}`")),
        }
    }

    fn emit_builtin(&mut self, name: &str, argc: usize) -> Result<(), String> {
        let check_argc = |expected: usize| -> Result<(), String> {
            if argc != expected {
                Err(format!("`{name}` 需要 {expected} 个参数，收到 {argc} 个"))
            } else {
                Ok(())
            }
        };
        match name {
            "sin" => {
                check_argc(1)?;
                self.ops.push(Op::Sin);
            }
            "cos" => {
                check_argc(1)?;
                self.ops.push(Op::Cos);
            }
            "tan" => {
                check_argc(1)?;
                self.ops.push(Op::Tan);
            }
            "asin" => {
                check_argc(1)?;
                self.ops.push(Op::Asin);
            }
            "acos" => {
                check_argc(1)?;
                self.ops.push(Op::Acos);
            }
            "atan" => {
                check_argc(1)?;
                self.ops.push(Op::Atan);
            }
            "sinh" => {
                check_argc(1)?;
                self.ops.push(Op::Sinh);
            }
            "cosh" => {
                check_argc(1)?;
                self.ops.push(Op::Cosh);
            }
            "tanh" => {
                check_argc(1)?;
                self.ops.push(Op::Tanh);
            }
            "sqrt" => {
                check_argc(1)?;
                self.ops.push(Op::Sqrt);
            }
            "abs" => {
                check_argc(1)?;
                self.ops.push(Op::Abs);
            }
            "exp" => {
                check_argc(1)?;
                self.ops.push(Op::Exp);
            }
            "exprel" => {
                check_argc(1)?;
                self.ops.push(Op::Exprel);
            }
            "ln" => {
                check_argc(1)?;
                self.ops.push(Op::Ln);
            }
            "log" | "log10" => {
                check_argc(1)?;
                self.ops.push(Op::Log10);
            }
            "floor" => {
                check_argc(1)?;
                self.ops.push(Op::Floor);
            }
            "ceil" => {
                check_argc(1)?;
                self.ops.push(Op::Ceil);
            }
            "sign" => {
                check_argc(1)?;
                self.ops.push(Op::Sign);
            }
            "atan2" => {
                check_argc(2)?;
                self.ops.push(Op::Atan2);
            }
            "pow" => {
                check_argc(2)?;
                self.ops.push(Op::Pow);
            }
            "clamp" => {
                check_argc(3)?;
                self.ops.push(Op::Clamp);
            }
            "min" => {
                if argc < 2 {
                    return Err("`min` 至少需要 2 个参数".to_owned());
                }
                for _ in 1..argc {
                    self.ops.push(Op::Min);
                }
            }
            "max" => {
                if argc < 2 {
                    return Err("`max` 至少需要 2 个参数".to_owned());
                }
                for _ in 1..argc {
                    self.ops.push(Op::Max);
                }
            }
            _ => return Err(format!("未知数学函数 `{name}`")),
        }
        Ok(())
    }
}

impl CompiledExpr {
    /// 将数学表达式一次编译为按变量槽位寻址的扁平栈式字节码，并在编译期严格校验全部标识符与函数名。
    pub fn compile(expr: &str, var_names: &[&str]) -> Result<Self, String> {
        let tokens = tokenize(expr)?;
        if tokens.is_empty() {
            return Err("数学表达式不能为空".to_owned());
        }
        let mut compiler = BytecodeCompiler {
            tokens: &tokens,
            pos: 0,
            var_names,
            ops: Vec::with_capacity(tokens.len()),
        };
        compiler.compile_complete()?;
        Ok(Self { ops: compiler.ops })
    }

    /// 复用调用方 `stack` 缓冲区执行字节码（单次求值零堆分配）。
    #[inline]
    pub fn eval(&self, env: &[f64], stack: &mut Vec<f64>) -> f64 {
        stack.clear();
        let mut pc = 0usize;
        let len = self.ops.len();
        while pc < len {
            match self.ops[pc] {
                Op::PushConst(v) => stack.push(v),
                Op::LoadVar(idx) => stack.push(*env.get(idx).unwrap_or(&0.0)),
                Op::Neg => {
                    if let Some(top) = stack.last_mut() {
                        *top = -*top;
                    }
                }
                Op::Add => {
                    let b = stack.pop().unwrap_or(0.0);
                    if let Some(a) = stack.last_mut() {
                        *a += b;
                    }
                }
                Op::Sub => {
                    let b = stack.pop().unwrap_or(0.0);
                    if let Some(a) = stack.last_mut() {
                        *a -= b;
                    }
                }
                Op::Mul => {
                    let b = stack.pop().unwrap_or(0.0);
                    if let Some(a) = stack.last_mut() {
                        *a *= b;
                    }
                }
                Op::Div => {
                    let b = stack.pop().unwrap_or(1.0);
                    if let Some(a) = stack.last_mut() {
                        *a /= b;
                    }
                }
                Op::Pow => {
                    let b = stack.pop().unwrap_or(0.0);
                    if let Some(a) = stack.last_mut() {
                        *a = a.powf(b);
                    }
                }
                Op::Cmp(c) => {
                    let b = stack.pop().unwrap_or(0.0);
                    if let Some(a) = stack.last_mut() {
                        *a = if c.eval(*a, b) { 1.0 } else { 0.0 };
                    }
                }
                Op::JumpIfFalse(target) => {
                    let cond = stack.pop().unwrap_or(0.0);
                    if cond.is_nan() || cond == 0.0 {
                        pc = target;
                        continue;
                    }
                }
                Op::Jump(target) => {
                    pc = target;
                    continue;
                }
                Op::Sin => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.sin();
                    }
                }
                Op::Cos => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.cos();
                    }
                }
                Op::Tan => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.tan();
                    }
                }
                Op::Asin => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.asin();
                    }
                }
                Op::Acos => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.acos();
                    }
                }
                Op::Atan => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.atan();
                    }
                }
                Op::Sinh => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.sinh();
                    }
                }
                Op::Cosh => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.cosh();
                    }
                }
                Op::Tanh => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.tanh();
                    }
                }
                Op::Atan2 => {
                    let b = stack.pop().unwrap_or(0.0);
                    if let Some(a) = stack.last_mut() {
                        *a = a.atan2(b);
                    }
                }
                Op::Sqrt => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.sqrt();
                    }
                }
                Op::Abs => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.abs();
                    }
                }
                Op::Exp => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.exp();
                    }
                }
                Op::Exprel => {
                    if let Some(a) = stack.last_mut() {
                        *a = eval_exprel(*a);
                    }
                }
                Op::Ln => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.ln();
                    }
                }
                Op::Log10 => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.log10();
                    }
                }
                Op::Floor => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.floor();
                    }
                }
                Op::Ceil => {
                    if let Some(a) = stack.last_mut() {
                        *a = a.ceil();
                    }
                }
                Op::Sign => {
                    if let Some(a) = stack.last_mut() {
                        *a = if *a > 0.0 {
                            1.0
                        } else if *a < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                    }
                }
                Op::Min => {
                    let b = stack.pop().unwrap_or(f64::INFINITY);
                    if let Some(a) = stack.last_mut() {
                        *a = a.min(b);
                    }
                }
                Op::Max => {
                    let b = stack.pop().unwrap_or(f64::NEG_INFINITY);
                    if let Some(a) = stack.last_mut() {
                        *a = a.max(b);
                    }
                }
                Op::Clamp => {
                    let hi = stack.pop().unwrap_or(0.0);
                    let lo = stack.pop().unwrap_or(0.0);
                    if let Some(a) = stack.last_mut() {
                        let (l, h) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                        *a = a.clamp(l, h);
                    }
                }
            }
            pc += 1;
        }
        stack.pop().unwrap_or(0.0)
    }
}

/// 采样复用同一组词元，避免每个网格点重复分词和分配字符串。
pub(crate) struct MathExpression(Vec<Token>);

impl MathExpression {
    pub(crate) fn parse(expr: &str) -> Result<Self, String> {
        tokenize(expr).map(Self)
    }

    pub(crate) fn eval(&self, vars: &HashMap<String, f64>) -> Result<f64, String> {
        Parser {
            tokens: &self.0,
            pos: 0,
            vars,
        }
        .parse_complete()
    }
}

/// 在给定变量绑定下求值标量数学表达式。
pub fn eval_math_expr(expr: &str, vars: &HashMap<String, f64>) -> Result<f64, String> {
    MathExpression::parse(expr)?.eval(vars)
}
