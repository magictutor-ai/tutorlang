// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "TutorLang",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(name: "TutorLang", targets: ["TutorLang"]),
    ],
    targets: [
        .target(
            name: "TutorLang",
            path: "Sources/TutorLang"
        ),
    ]
)
