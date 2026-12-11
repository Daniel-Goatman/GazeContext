import AppKit
import ApplicationServices
import Carbon
import Foundation

enum AutoInsertResult: Sendable, Equatable {
    case pasted(appName: String)
    case copiedOnly(reason: String)
}

/// Battle-tested macOS auto-insert service:
/// primes Electron/Chromium accessibility trees on session start, writes the finished
/// Markdown to `NSPasteboard.general`, verifies Accessibility trust & editable focus
/// (respecting `IsSecureEventInputEnabled()` and excluded system apps), and synthesizes `⌘V`.
@MainActor
final class AutoInsertService {
    private static let neverPasteWithoutFieldBundleIDs: Set<String> = [
        "com.apple.finder",
        "com.apple.loginwindow",
        "com.apple.SecurityAgent",
        "com.apple.ScreenSaver.Engine",
    ]

    private static let enhancedUIBrowserBundleIDs: Set<String> = [
        "com.google.Chrome",
        "com.google.Chrome.beta",
        "com.google.Chrome.canary",
        "org.chromium.Chromium",
        "com.vivaldi.Vivaldi",
        "com.brave.Browser",
        "com.microsoft.edgemac",
        "company.thebrowser.Browser",
        "com.operasoftware.Opera",
    ]

    private static let editableRoles: Set<String> = [
        kAXTextFieldRole as String,
        kAXTextAreaRole as String,
        kAXComboBoxRole as String,
        "AXSearchField",
    ]

    init() {}

    /// Asks the frontmost app (Electron/Chromium) to build its accessibility tree when
    /// dictation begins so focus inspection is instant when dictation finishes.
    func primeFrontmostApplicationAccessibility() {
        guard AXIsProcessTrusted() else { return }
        guard let frontApp = NSWorkspace.shared.frontmostApplication,
              frontApp.processIdentifier > 0,
              frontApp.processIdentifier != ProcessInfo.processInfo.processIdentifier else {
            return
        }
        let pid = frontApp.processIdentifier
        let bundleID = frontApp.bundleIdentifier
        DispatchQueue.global(qos: .utility).async {
            let appEl = AXUIElementCreateApplication(pid)
            AXUIElementSetMessagingTimeout(appEl, 0.2)
            _ = AXUIElementSetAttributeValue(appEl, "AXManualAccessibility" as CFString, kCFBooleanTrue)
            if let bundleID, Self.enhancedUIBrowserBundleIDs.contains(bundleID) {
                _ = AXUIElementSetAttributeValue(appEl, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
            }
        }
    }

    /// Always copies `text` to the clipboard, then automatically posts `⌘V` into the
    /// frontmost app if Accessibility is granted and a valid insertion target is focused.
    func insertByPasting(_ text: String, dictatedIntoPID: pid_t?) async -> AutoInsertResult {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)

        guard AXIsProcessTrusted() else {
            return .copiedOnly(reason: "Accessibility not granted (copied to clipboard)")
        }

        guard let targetApp = NSWorkspace.shared.frontmostApplication else {
            return .copiedOnly(reason: "No active app (copied to clipboard)")
        }

        let ownPID = ProcessInfo.processInfo.processIdentifier
        let targetPID = targetApp.processIdentifier
        guard targetPID > 0, targetPID != ownPID else {
            return .copiedOnly(reason: "Own app frontmost (copied to clipboard)")
        }

        guard !IsSecureEventInputEnabled() else {
            return .copiedOnly(reason: "Secure input active (copied to clipboard)")
        }

        let bundleID = targetApp.bundleIdentifier ?? ""
        let appName = targetApp.localizedName ?? bundleID
        let hasEditable = Self.hasFocusedEditableElement(pid: targetPID, bundleID: bundleID)
        let sameAppAsDictation = dictatedIntoPID.map { $0 == targetPID } ?? true
        let canPasteWithoutConfirmedField = sameAppAsDictation
            && !Self.neverPasteWithoutFieldBundleIDs.contains(bundleID)

        guard hasEditable || canPasteWithoutConfirmedField else {
            return .copiedOnly(reason: "No editable field in \(appName) (copied to clipboard)")
        }

        // Brief settle so the pasteboard write is visible before Cmd+V arrives.
        try? await Task.sleep(for: .milliseconds(40))
        Self.postCommandV()
        try? await Task.sleep(for: .milliseconds(100))
        return .pasted(appName: appName)
    }

    private static func hasFocusedEditableElement(pid: pid_t, bundleID: String) -> Bool {
        let appEl = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appEl, 0.25)

        var focusedValue: CFTypeRef?
        var err = AXUIElementCopyAttributeValue(appEl, kAXFocusedUIElementAttribute as CFString, &focusedValue)
        if err != .success || focusedValue == nil {
            // Enable Electron/Chromium manual accessibility and retry once briefly.
            _ = AXUIElementSetAttributeValue(appEl, "AXManualAccessibility" as CFString, kCFBooleanTrue)
            if enhancedUIBrowserBundleIDs.contains(bundleID) {
                _ = AXUIElementSetAttributeValue(appEl, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
            }
            usleep(60_000)
            err = AXUIElementCopyAttributeValue(appEl, kAXFocusedUIElementAttribute as CFString, &focusedValue)
        }

        guard err == .success, let rawEl = focusedValue, CFGetTypeID(rawEl) == AXUIElementGetTypeID() else {
            return false
        }
        let focusedEl = unsafeBitCast(rawEl, to: AXUIElement.self)

        var roleValue: CFTypeRef?
        if AXUIElementCopyAttributeValue(focusedEl, kAXRoleAttribute as CFString, &roleValue) == .success,
           let role = roleValue as? String {
            if editableRoles.contains(role) {
                return true
            }
        }

        var isSettable: DarwinBoolean = false
        if AXUIElementIsAttributeSettable(focusedEl, kAXValueAttribute as CFString, &isSettable) == .success,
           isSettable.boolValue {
            return true
        }
        return false
    }

    private static func postCommandV() {
        let source = CGEventSource(stateID: .hidSystemState)
        let keyV: CGKeyCode = 9 // kVK_ANSI_V
        guard let keyDown = CGEvent(keyboardEventSource: source, virtualKey: keyV, keyDown: true),
              let keyUp = CGEvent(keyboardEventSource: source, virtualKey: keyV, keyDown: false) else {
            return
        }
        keyDown.flags = .maskCommand
        keyUp.flags = .maskCommand
        keyDown.post(tap: .cghidEventTap)
        keyUp.post(tap: .cghidEventTap)
    }
}
