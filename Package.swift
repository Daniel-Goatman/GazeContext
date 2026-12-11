// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GazeContext",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "GazeContextCore", targets: ["GazeContextCore"]),
        .library(name: "GazeEstimator", targets: ["GazeEstimator"]),
        .library(name: "TextBoxTracker", targets: ["TextBoxTracker"]),
        .library(name: "DictationRunner", targets: ["DictationRunner"]),
        .executable(name: "GazeContextApp", targets: ["GazeContextApp"]),
    ],
    targets: [
        .target(
            name: "GazeContextCore",
            dependencies: []
        ),
        .target(
            name: "GazeEstimator",
            dependencies: ["GazeContextCore"]
        ),
        .target(
            name: "TextBoxTracker",
            dependencies: ["GazeContextCore"]
        ),
        .target(
            name: "DictationRunner",
            dependencies: ["GazeContextCore"]
        ),
        .executableTarget(
            name: "GazeContextApp",
            dependencies: [
                "GazeContextCore",
                "GazeEstimator",
                "TextBoxTracker",
                "DictationRunner",
            ]
        ),
        .testTarget(
            name: "GazeContextCoreTests",
            dependencies: ["GazeContextCore"]
        ),
        .testTarget(
            name: "GazeEstimatorTests",
            dependencies: ["GazeEstimator", "GazeContextCore"]
        ),
        .testTarget(
            name: "TextBoxTrackerTests",
            dependencies: ["TextBoxTracker", "GazeContextCore"]
        ),
        .testTarget(
            name: "SystemIntegrationTests",
            dependencies: [
                "GazeContextCore",
                "GazeEstimator",
                "TextBoxTracker",
                "DictationRunner",
            ]
        ),
    ]
)
