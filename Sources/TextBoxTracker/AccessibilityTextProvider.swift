import Foundation
import CoreGraphics
import AppKit
@preconcurrency import ApplicationServices
import GazeContextCore

/// Option C: Queries macOS Accessibility (`AXUIElement`) for the focused application's
/// text areas, static text, and code editor bounds. Degrades cleanly to `[]` when
/// Accessibility permission is not granted.
public struct AccessibilityTextProvider: ScreenTextDetector {
    public let maxTraversalDepth: Int
    public let maxVisitedNodes: Int
    public let displayBounds: CGRect

    public var name: String { "AccessibilityAX" }

    public init(
        maxTraversalDepth: Int = 8,
        maxVisitedNodes: Int = 250,
        displayBounds: CGRect = CGDisplayBounds(CGMainDisplayID())
    ) {
        self.maxTraversalDepth = maxTraversalDepth
        self.maxVisitedNodes = maxVisitedNodes
        self.displayBounds = displayBounds.width > 0 && displayBounds.height > 0
            ? displayBounds
            : CGRect(x: 0, y: 0, width: 1920, height: 1080)
    }

    /// Returns whether this process currently has macOS Accessibility trust.
    public static func isTrusted(promptIfUntrusted: Bool = false) -> Bool {
        if promptIfUntrusted {
            let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
            return AXIsProcessTrustedWithOptions(options)
        }
        return AXIsProcessTrusted()
    }

    public func detectTextBlocks(
        in image: CGImage,
        gazeHint: NormalizedPoint? = nil,
        appName: String? = nil,
        windowTitle: String? = nil
    ) throws -> [ScreenTextBlock] {
        queryFocusedAppTextBlocks(appNameOverride: appName, windowTitleOverride: windowTitle)
    }

    /// Queries the frontmost application's focused window via `AXUIElement`.
    /// Returns an empty array if Accessibility permissions are not granted.
    public func queryFocusedAppTextBlocks(
        appNameOverride: String? = nil,
        windowTitleOverride: String? = nil
    ) -> [ScreenTextBlock] {
        guard Self.isTrusted(promptIfUntrusted: false) else {
            return []
        }

        let frontApp = NSWorkspace.shared.frontmostApplication
        guard let pid = frontApp?.processIdentifier else {
            return []
        }

        let resolvedAppName = appNameOverride ?? frontApp?.localizedName
        let appElement = AXUIElementCreateApplication(pid)

        var focusedWindowRef: CFTypeRef?
        let windowStatus = AXUIElementCopyAttributeValue(
            appElement,
            kAXFocusedWindowAttribute as CFString,
            &focusedWindowRef
        )
        guard windowStatus == .success, let windowObj = focusedWindowRef else {
            return []
        }
        let windowElement = windowObj as! AXUIElement

        let resolvedWindowTitle = windowTitleOverride ?? copyStringAttribute(windowElement, kAXTitleAttribute as CFString)

        var blocks: [ScreenTextBlock] = []
        var visited = 0
        traverse(
            element: windowElement,
            depth: 0,
            visited: &visited,
            appName: resolvedAppName,
            windowTitle: resolvedWindowTitle,
            results: &blocks
        )
        return blocks
    }

    private static let textRoles: Set<String> = [
        kAXTextAreaRole as String,
        kAXStaticTextRole as String,
        kAXTextFieldRole as String,
        "AXWebArea",
        "AXHeading",
        "AXCell"
    ]

    private func traverse(
        element: AXUIElement,
        depth: Int,
        visited: inout Int,
        appName: String?,
        windowTitle: String?,
        results: inout [ScreenTextBlock]
    ) {
        guard depth <= maxTraversalDepth, visited < maxVisitedNodes else { return }
        visited += 1

        let role = copyStringAttribute(element, kAXRoleAttribute as CFString) ?? ""
        if Self.textRoles.contains(role),
           let text = extractText(from: element),
           let rect = extractNormalizedRect(from: element),
           rect.width > 0.01, rect.height > 0.008 {
            let lineCount = max(1, text.split(separator: "\n", omittingEmptySubsequences: false).count)
            let id = "ax-\(role)-\(visited)"
            results.append(
                ScreenTextBlock(
                    id: id,
                    boundingBox: rect,
                    text: text,
                    confidence: 1.0,
                    appName: appName,
                    windowTitle: windowTitle,
                    lineCount: lineCount
                )
            )
            // Don't descend inside leaf text controls.
            if role == (kAXTextAreaRole as String) || role == (kAXStaticTextRole as String) || role == (kAXTextFieldRole as String) {
                return
            }
        }

        var childrenRef: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &childrenRef)
        guard status == .success, let children = childrenRef as? [AXUIElement] else {
            return
        }

        for child in children {
            guard visited < maxVisitedNodes else { break }
            traverse(
                element: child,
                depth: depth + 1,
                visited: &visited,
                appName: appName,
                windowTitle: windowTitle,
                results: &results
            )
        }
    }

    private func extractText(from element: AXUIElement) -> String? {
        for attr in [kAXValueAttribute, kAXTitleAttribute, kAXDescriptionAttribute] {
            if let value = copyStringAttribute(element, attr as CFString) {
                let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    return trimmed
                }
            }
        }
        return nil
    }

    private func extractNormalizedRect(from element: AXUIElement) -> NormalizedRect? {
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &posRef) == .success,
              AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &sizeRef) == .success,
              let posVal = posRef, let sizeVal = sizeRef else {
            return nil
        }

        var point = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(posVal as! AXValue, .cgPoint, &point),
              AXValueGetValue(sizeVal as! AXValue, .cgSize, &size),
              size.width > 0, size.height > 0 else {
            return nil
        }

        let nx = (Double(point.x) - Double(displayBounds.origin.x)) / Double(displayBounds.width)
        let ny = (Double(point.y) - Double(displayBounds.origin.y)) / Double(displayBounds.height)
        let nw = Double(size.width) / Double(displayBounds.width)
        let nh = Double(size.height) / Double(displayBounds.height)

        let clampedX = min(max(nx, 0.0), 1.0)
        let clampedY = min(max(ny, 0.0), 1.0)
        let clampedW = min(max(nw, 0.0), 1.0 - clampedX)
        let clampedH = min(max(nh, 0.0), 1.0 - clampedY)
        return NormalizedRect(x: clampedX, y: clampedY, width: clampedW, height: clampedH)
    }

    private func copyStringAttribute(_ element: AXUIElement, _ attribute: CFString) -> String? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute, &value) == .success else {
            return nil
        }
        return value as? String
    }
}

/// Combines Accessibility text blocks with a Vision OCR fallback/complement.
/// If AX is unavailable or doesn't cover the gaze region, falls back to Vision OCR.
/// When both return results, merges them and deduplicates overlapping boxes (preferring AX text).
public struct HybridTextDetector: ScreenTextDetector {
    public let accessibilityProvider: AccessibilityTextProvider
    public let visionFallback: any ScreenTextDetector
    public let mergeIoUThreshold: Double

    public var name: String {
        "Hybrid(\(accessibilityProvider.name)+\(visionFallback.name))"
    }

    public init(
        accessibilityProvider: AccessibilityTextProvider = AccessibilityTextProvider(),
        visionFallback: any ScreenTextDetector = GazeROIVisionTextDetector(),
        mergeIoUThreshold: Double = 0.5
    ) {
        self.accessibilityProvider = accessibilityProvider
        self.visionFallback = visionFallback
        self.mergeIoUThreshold = mergeIoUThreshold
    }

    public func detectTextBlocks(
        in image: CGImage,
        gazeHint: NormalizedPoint? = nil,
        appName: String? = nil,
        windowTitle: String? = nil
    ) throws -> [ScreenTextBlock] {
        let axBlocks = (try? accessibilityProvider.detectTextBlocks(
            in: image,
            gazeHint: gazeHint,
            appName: appName,
            windowTitle: windowTitle
        )) ?? []

        // If AX found a block directly containing the gaze point, we can still enrich or return fast.
        if !axBlocks.isEmpty, let gaze = gazeHint, axBlocks.contains(where: { $0.boundingBox.contains(gaze) }) {
            return axBlocks
        }

        let visionBlocks = try visionFallback.detectTextBlocks(
            in: image,
            gazeHint: gazeHint,
            appName: appName,
            windowTitle: windowTitle
        )

        guard !axBlocks.isEmpty else {
            return visionBlocks
        }

        var merged = axBlocks
        for vBlock in visionBlocks {
            let overlapsAX = axBlocks.contains { ax in
                ax.boundingBox.iou(with: vBlock.boundingBox) >= mergeIoUThreshold
            }
            if !overlapsAX {
                merged.append(vBlock)
            }
        }
        return merged
    }
}
