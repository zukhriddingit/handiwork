import Carbon
import CoreGraphics

/// An event sink can supply a layout. Without one, text uses the Unicode-only path.
protocol TypingLayoutProviding: EventPosting {
    @MainActor func typingLayout() -> TypingLayout
}

struct TypingLayout: Sendable {
    struct Stroke: Equatable, Sendable {
        let code: CGKeyCode
        let modifiers: [Modifier]
        let text: String?
    }

    private var keys: [Character: Stroke] = [:]

    init() {}

    /// Only text-producing physical keys. Never turn a function, navigation or keypad
    /// Enter key into typed text, even if a custom layout assigns it printable output.
    init(translate: (CGKeyCode, [Modifier]) -> String?) {
        let main: [CGKeyCode] = (0...50).filter { !KeyCodes.isNamedKey($0) } + [93, 94]
        let keypad: [CGKeyCode] = [65, 67, 69, 75, 78, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91, 92, 95]
        for codes in [main, keypad] {
            for modifiers: [Modifier] in [[], [.shift], [.alt], [.shift, .alt]] {
                for code in codes {
                    guard let text = translate(code, modifiers), text.count == 1, let ch = text.first,
                          !text.utf16.contains(where: { $0 < 32 || KeyCodes.isUntypable($0) }),
                          keys[ch] == nil else { continue }
                    keys[ch] = Stroke(code: code, modifiers: modifiers, text: text)
                }
            }
        }
    }

    /// Keep adjacent unmapped graphemes in one Unicode event within the checked chunk.
    func strokes(in chunk: String) -> [Stroke] {
        var out: [Stroke] = []
        var fallback = ""
        func flush() {
            guard !fallback.isEmpty else { return }
            out.append(Stroke(code: 0, modifiers: [], text: fallback))
            fallback = ""
        }
        for ch in chunk {
            if let key = keys[ch] {
                flush()
                out.append(Stroke(code: key.code, modifiers: key.modifiers, text: String(ch)))
            } else {
                fallback.append(ch)
            }
        }
        flush()
        return out
    }
}

extension CGEventPoster: TypingLayoutProviding {
    /// TIS runs on the main thread. Snapshot once per step, before any focus reads or presses.
    @MainActor func typingLayout() -> TypingLayout {
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let property = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else {
            return TypingLayout()
        }
        return withExtendedLifetime(source) {
            let data = Unmanaged<CFData>.fromOpaque(property).takeUnretainedValue()
            guard CFDataGetLength(data) >= MemoryLayout<UCKeyboardLayout>.size,
                  let bytes = CFDataGetBytePtr(data) else { return TypingLayout() }
            let layout = UnsafeRawPointer(bytes).assumingMemoryBound(to: UCKeyboardLayout.self)
            let keyboard = UInt32(LMGetKbdType())
            return TypingLayout { code, modifiers in
                var flags: UInt32 = 0
                if modifiers.contains(.shift) { flags |= UInt32(shiftKey) }
                if modifiers.contains(.alt) { flags |= UInt32(optionKey) }
                // Start from neutral state every time. A dead key is not its spacing accent.
                var dead: UInt32 = 0
                var length = 0
                var units = [UniChar](repeating: 0, count: 16)
                let status = UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), flags >> 8,
                                            keyboard, 0, &dead, units.count, &length, &units)
                guard status == noErr, dead == 0, length > 0 else { return nil }
                return String(decoding: units.prefix(length), as: UTF16.self)
            }
        }
    }
}
