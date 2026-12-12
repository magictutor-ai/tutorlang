import Foundation
#if canImport(SwiftUI)
import SwiftUI
#endif

/// TutorLang 课程输入载荷（透传至内嵌 NSH `<TutorPlayer>`）。
public struct TutorLessonSource: Sendable, Equatable {
    public var id: String
    public var title: String
    public var source: String

    public init(id: String, title: String, source: String) {
        self.id = id
        self.title = title
        self.source = source
    }
}

/// TutorLang 原生外壳协议：由宿主工程接入 `NativeShell.xcframework`（`NshAppView`）后通过 `nsh/host` 通道转发。
public protocol TutorHostBridge: AnyObject {
    func setLesson(_ lesson: TutorLessonSource)
    func focusCard(_ cardId: String)
}

#if canImport(SwiftUI)
/// SwiftUI 宿主包装视图（宿主链接 `NativeShell.xcframework` 后挂载 `NshAppView` 并转发 `source` 与 `focusCard`）。
@available(iOS 16.0, macOS 13.0, *)
public struct TutorPlayerView: View {
    public let lesson: TutorLessonSource

    public init(lesson: TutorLessonSource) {
        self.lesson = lesson
    }

    public var body: some View {
        Text(lesson.title)
            .accessibilityLabel("TutorLang Player: \(lesson.title)")
    }
}
#endif
