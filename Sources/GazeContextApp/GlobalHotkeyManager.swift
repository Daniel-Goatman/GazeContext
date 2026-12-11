import Foundation
import Carbon

/// Registers a global macOS hotkey via Carbon `RegisterEventHotKey` (works across all apps
/// without requiring Accessibility or Input Monitoring permissions).
@MainActor
final class GlobalHotkeyManager {
    private var hotKeyRef: EventHotKeyRef?
    private var eventHandlerRef: EventHandlerRef?
    private var onTrigger: (() -> Void)?

    // Store active instance for the C callback trampoline.
    private nonisolated(unsafe) static var sharedHandler: (() -> Void)?

    init() {}

    /// Registers `Control + Option + G` (`⌃⌥G`) as the global session toggle hotkey.
    @discardableResult
    func registerControlOptionG(onTrigger: @escaping () -> Void) -> Bool {
        unregister()
        self.onTrigger = onTrigger
        Self.sharedHandler = onTrigger

        var eventType = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )

        let statusHandler = InstallEventHandler(
            GetApplicationEventTarget(),
            { _, _, _ -> OSStatus in
                Task { @MainActor in
                    GlobalHotkeyManager.sharedHandler?()
                }
                return noErr
            },
            1,
            &eventType,
            nil,
            &eventHandlerRef
        )
        guard statusHandler == noErr else { return false }

        let hotKeyID = EventHotKeyID(signature: OSType(0x475A4354), id: 1) // 'GZCT'
        let modifiers: UInt32 = UInt32(controlKey | optionKey)
        let gKeyCode: UInt32 = 5 // kVK_ANSI_G

        let statusKey = RegisterEventHotKey(
            gKeyCode,
            modifiers,
            hotKeyID,
            GetApplicationEventTarget(),
            0,
            &hotKeyRef
        )
        return statusKey == noErr
    }

    func unregister() {
        if let ref = hotKeyRef {
            UnregisterEventHotKey(ref)
            hotKeyRef = nil
        }
        if let handler = eventHandlerRef {
            RemoveEventHandler(handler)
            eventHandlerRef = nil
        }
        Self.sharedHandler = nil
        onTrigger = nil
    }
}
