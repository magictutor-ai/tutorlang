use super::*;

#[test]
fn splits_chinese_by_punctuation_and_balances_long_clause() {
    // 26 个汉字无标点长句（52 视觉列 > 40）：应均衡切成两屏而非 20 + 6 孤字
    let long_zh = "向量加法在几何上对应着把两个箭头首尾相接形成三角形的对角线";
    let cues = split_caption_cues(long_zh, 40);
    assert_eq!(cues.len(), 2, "expected 2 balanced cues, got {cues:?}");
    assert!(cues[0].visual_width <= 40 && cues[1].visual_width <= 40);
    let diff = cues[0].visual_width.abs_diff(cues[1].visual_width);
    assert!(
        diff <= 8,
        "expected balanced split, got widths {}, {}",
        cues[0].visual_width,
        cues[1].visual_width
    );

    // 带逗号与句号的自然教学长句
    let punctuated = "我们先看横向分量，再看纵向分量。把它们首尾相接，就能得到最终的合向量！";
    let cues2 = split_caption_cues(punctuated, 40);
    assert_eq!(cues2.len(), 2, "got {cues2:?}");
    assert!(cues2[0].text.ends_with('。'));
    assert!(cues2[1].text.ends_with('！'));
}

#[test]
fn preserves_decimal_numbers_and_never_splits_english_words() {
    let en = "When gravity is 9.81 m/s^2 and mass is 1,000 kg, the downward force increases linearly with time.";
    let cues = split_caption_cues(en, 40);
    assert!(cues.len() >= 2, "got {cues:?}");
    let joined = cues
        .iter()
        .map(|c| c.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(joined.contains("9.81"));
    assert!(joined.contains("1,000"));
    for cue in &cues {
        assert!(cue.visual_width <= 40, "cue exceeded 40 cols: {cue:?}");
    }
}

#[test]
fn splits_unspaced_thai_using_icu_segmenter_dictionary() {
    // 无空格泰语长句：icu_segmenter 必须按泰语词边界切分而不是整句溢出
    let thai =
        "การบวกเวกเตอร์ในระบบพิกัดฉากสามารถหาได้จากการนำองค์ประกอบในแนวแกนเอกซ์และแกนวายมาบวกกันโดยตรง";
    let cues = split_caption_cues(thai, 40);
    assert!(
        cues.len() >= 2,
        "expected Thai sentence to split into >=2 cues, got {cues:?}"
    );
    for cue in &cues {
        assert!(cue.visual_width <= 40, "Thai cue exceeded 40 cols: {cue:?}");
    }
}

#[test]
fn handles_arabic_with_diacritics_and_japanese() {
    // 阿拉伯语含元音附标（Tashkeel 计宽为 0）与阿拉伯逗号 `،`
    let ar = "نَجْمَعُ المُتَّجِهَاتِ بِجَمْعِ المُرَكَّبَاتِ الأُفُقِيَّةِ، ثُمَّ نَجْمَعُ المُرَكَّبَاتِ الرَّأْسِيَّةَ بِدِقَّةٍ.";
    let cues_ar = split_caption_cues(ar, 40);
    assert!(cues_ar.len() >= 2, "expected Arabic split, got {cues_ar:?}");

    // 日语含标点禁则
    let ja = "ベクトルの足し算は、横の成分と縦の成分をそれぞれ足すだけで簡単に求められます。";
    let cues_ja = split_caption_cues(ja, 40);
    assert!(
        cues_ja.len() >= 2,
        "expected Japanese split, got {cues_ja:?}"
    );
    for cue in &cues_ja {
        assert!(!cue.text.starts_with('、') && !cue.text.starts_with('。'));
    }
}

#[test]
fn active_caption_slice_uses_tts_marks_and_offline_fallback() {
    let text = "先拖动蓝色端点。再观察长度变化！";
    let cues = split_caption_cues(text, 40);
    assert_eq!(cues.len(), 2);

    // 离线权重切屏
    assert_eq!(
        active_caption_slice(text, 200.0, 4000.0, None, 40),
        cues[0].text
    );
    assert_eq!(
        active_caption_slice(text, 3500.0, 4000.0, None, 40),
        cues[1].text
    );

    // TTS 精准对齐：第二句在 2600ms 才开始说
    let marks = vec![
        TimedCaptionMark {
            text_start: 0,
            text_end: cues[0].utf16_end,
            relative_ms: 0.0,
        },
        TimedCaptionMark {
            text_start: cues[1].utf16_start,
            text_end: cues[1].utf16_end,
            relative_ms: 2600.0,
        },
    ];
    assert_eq!(
        active_caption_slice(text, 2400.0, 4000.0, Some(&marks), 40),
        cues[0].text
    );
    assert_eq!(
        active_caption_slice(text, 2650.0, 4000.0, Some(&marks), 40),
        cues[1].text
    );
}
