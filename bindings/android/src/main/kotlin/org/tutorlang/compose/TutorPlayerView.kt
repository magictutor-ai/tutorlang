package org.tutorlang.compose

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier

/**
 * TutorLang 课程源码与主题配置。
 */
data class TutorLessonSource(
    val id: String,
    val title: String,
    val source: String,
)

/**
 * Jetpack Compose 包装入口：宿主依赖 `nsh.aar` 后在此挂载 `NshView` 并将 [lesson] 经由 `nsh/host` 传入 Rust `<TutorPlayer>`。
 */
@Composable
fun TutorPlayerView(
    lesson: TutorLessonSource,
    modifier: Modifier = Modifier,
    theme: String = "light",
    onExcerpt: ((cardId: String, text: String) -> Unit)? = null,
) {
    // 宿主工程链接 nsh.aar 后以 AndroidView { NshView(...) } 挂载 tutorlang-reader。
    val _ = modifier to theme to onExcerpt
}
