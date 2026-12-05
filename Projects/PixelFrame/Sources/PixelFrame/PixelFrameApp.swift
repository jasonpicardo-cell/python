import CoreAudio
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private let model = AppModel.shared
    private let popover = NSPopover()

    // The menu-bar icon stays after the window is closed; quit from its menu (or ⌘Q).
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func applicationWillFinishLaunching(_ notification: Notification) {
        // Opened by "Open at Login": run silently as a menu-bar item, no window or Dock icon.
        let launchedAtLogin = NSAppleEventManager.shared().currentAppleEvent?
            .paramDescriptor(forKeyword: AEKeyword(keyAEPropData))?.enumCodeValue == OSType(keyAELaunchedAsLogInItem)
        // The login-item Apple event isn't always delivered (newer macOS), and "Reopen windows when
        // logging back in" relaunches without it: also treat a launch within a few minutes of boot
        // or of logging in as an automatic start.
        let recent: (TimeInterval?) -> Bool = { $0.map { $0 >= 0 && $0 < 300 } ?? false }
        if launchedAtLogin || recent(Self.secondsSinceBoot()) || recent(Self.secondsSinceConsoleLogin()) {
            WindowOpener.startHidden()
            NSApp.setActivationPolicy(.accessory)
        }
    }

    private static func secondsSinceBoot() -> TimeInterval? {
        var boot = timeval(); var size = MemoryLayout<timeval>.stride
        guard sysctlbyname("kern.boottime", &boot, &size, nil, 0) == 0 else { return nil }
        return Date().timeIntervalSince1970 - TimeInterval(boot.tv_sec)
    }

    /// Time since the user logged in at the Mac's own screen (the login can come long after boot).
    private static func secondsSinceConsoleLogin() -> TimeInterval? {
        setutxent(); defer { endutxent() }
        var latest: TimeInterval?
        while let e = getutxent() {
            guard e.pointee.ut_type == Int16(USER_PROCESS) else { continue }
            let line = withUnsafeBytes(of: e.pointee.ut_line) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
            guard line == "console" else { continue }
            latest = max(latest ?? 0, TimeInterval(e.pointee.ut_tv.tv_sec))
        }
        return latest.map { Date().timeIntervalSince1970 - $0 }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let button = item.button {
            button.image = NSImage(systemSymbolName: "square.grid.3x3.fill", accessibilityDescription: "Pixel Frame")
            button.image?.isTemplate = true
            button.toolTip = "Click: monitor volume · Right-click: menu (menu has next image)"
            button.target = self
            button.action = #selector(statusClicked)
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }
        statusItem = item
        model.restoreMonitorChoices()

        // Closing the window drops back to menu-bar-only: no Dock icon, not in ⌘Tab.
        NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: nil, queue: .main) { note in
            guard let w = note.object as? NSWindow, w.title == "Pixel Frame" else { return }
            DispatchQueue.main.async {
                let stillOpen = NSApp.windows.contains { $0.title == "Pixel Frame" && $0 !== w && $0.isVisible }
                if !stillOpen {
                    NSApp.setActivationPolicy(.accessory)
                    // The window's SwiftUI tree was just torn down: give its memory back.
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { AppModel.returnMemoryToSystem() }
                }
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MonitorControl.enableAll()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        // Right after an automatic start, a "reopen" comes from macOS (e.g. a second launch by window
        // restoration), not from the user: stay in the menu bar.
        if WindowOpener.suppressing { return false }
        showMainWindow()
        return true
    }

    @objc private func statusClicked() {
        let event = NSApp.currentEvent
        if event?.type == .rightMouseUp || event?.modifierFlags.contains(.control) == true {
            showMenu()
        } else {
            toggleVolumePopover()
        }
    }

    private func toggleVolumePopover() {
        guard let button = statusItem?.button else { return }
        if popover.isShown { popover.performClose(nil); return }
        popover.behavior = .transient
        popover.contentViewController = NSHostingController(rootView: VolumePopover(onNext: { [weak self] in
            self?.popover.performClose(nil)
            self?.changeWallpaper(advance: true)
        }))
        popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
    }

    /// Dock icon right-click menu: same monitor toggles as the menu-bar icon.
    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? {
        model.refreshMonitors()
        let menu = NSMenu()
        addMonitorItems(to: menu)
        return menu
    }

    /// One checkable item per external monitor (ticked = on); choosing it switches that monitor off/on.
    private func addMonitorItems(to menu: NSMenu) {
        let monitors = model.monitors
        guard !monitors.isEmpty else { return }
        let header = NSMenuItem(title: "External Monitors", action: nil, keyEquivalent: "")
        header.isEnabled = false
        menu.addItem(header)
        for m in monitors {
            let item = menu.addItem(withTitle: m.name, action: #selector(menuToggleMonitor(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = m.id
            item.state = m.isOn ? .on : .off
        }
        if monitors.contains(where: { !$0.isOn }) {
            let all = menu.addItem(withTitle: "Turn All Monitors On", action: #selector(menuAllMonitorsOn), keyEquivalent: "")
            all.target = self
        }
    }

    @objc private func menuToggleMonitor(_ sender: NSMenuItem) {
        guard let id = sender.representedObject as? String,
              let m = model.monitors.first(where: { $0.id == id }) else { return }
        model.setMonitor(m, on: !m.isOn)
    }

    @objc private func menuAllMonitorsOn() {
        model.monitors.filter { !$0.isOn }.forEach { model.setMonitor($0, on: true) }
    }

    /// "Sound" section: one item per output device (ticked = current); choosing one routes sound to it.
    private func addSoundItems(to menu: NSMenu) {
        let devices = AudioOutput.outputDevices()
        guard !devices.isEmpty else { return }
        let header = NSMenuItem(title: "Sound", action: nil, keyEquivalent: "")
        header.isEnabled = false
        menu.addItem(header)
        for d in devices {
            let item = menu.addItem(withTitle: d.name, action: #selector(menuSelectSound(_:)), keyEquivalent: "")
            item.target = self
            item.tag = Int(d.id)
            item.state = d.isDefault ? .on : .off
        }
    }

    @objc private func menuSelectSound(_ sender: NSMenuItem) {
        AudioOutput.setDefault(AudioDeviceID(sender.tag))
    }

    private func showMenu() {
        model.refreshMonitors()
        let menu = NSMenu()
        if !model.monitors.isEmpty {
            addMonitorItems(to: menu)
            menu.addItem(.separator())
        }
        addSoundItems(to: menu)
        menu.addItem(.separator())
        menu.addItem(withTitle: "Next Image as Wallpaper", action: #selector(menuNext), keyEquivalent: "").target = self
        menu.addItem(withTitle: "Set Current Image as Wallpaper", action: #selector(menuCurrent), keyEquivalent: "").target = self
        let auto = menu.addItem(withTitle: "Auto-change Wallpaper", action: #selector(menuAuto), keyEquivalent: "")
        auto.target = self
        auto.state = model.autoWallpaper ? .on : .off
        let restore = menu.addItem(withTitle: "Restore System Wallpaper", action: #selector(menuRestore), keyEquivalent: "")
        restore.target = self
        restore.isEnabled = model.wallpaperIsActive
        menu.addItem(.separator())
        menu.addItem(withTitle: "Open Pixel Frame", action: #selector(menuOpen), keyEquivalent: "").target = self
        menu.addItem(withTitle: "Quit Pixel Frame", action: #selector(menuQuit), keyEquivalent: "q").target = self
        statusItem?.menu = menu
        statusItem?.button?.performClick(nil)
        statusItem?.menu = nil                      // restore click-to-action behaviour
    }

    @objc private func menuNext() { changeWallpaper(advance: true) }
    @objc private func menuCurrent() { changeWallpaper(advance: false) }
    @objc private func menuRestore() { model.removeWallpaper() }
    @objc private func menuAuto() { model.autoWallpaper.toggle() }
    @objc private func menuOpen() { showMainWindow() }
    @objc private func menuQuit() { NSApp.terminate(nil) }

    private func changeWallpaper(advance: Bool) {
        let ok = advance ? model.nextWallpaper() : model.applyWallpaper()
        guard ok else { showMainWindow(); return }   // nothing loaded yet: let the user add images
        flashIcon()
    }

    private func flashIcon() {
        guard let button = statusItem?.button else { return }
        let original = button.image
        button.image = NSImage(systemSymbolName: "checkmark.circle.fill", accessibilityDescription: "Wallpaper changed")
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { button.image = original }
    }

    private func showMainWindow() {
        WindowOpener.userAsked = true
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
        if let w = NSApp.windows.first(where: { $0.title == "Pixel Frame" }) {
            if w.isMiniaturized { w.deminiaturize(nil) }
            w.makeKeyAndOrderFront(nil)
        } else {
            WindowOpener.open?()                    // SwiftUI discarded the closed window: ask it for a new one
        }
    }
}

@main
struct PixelFrameApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    private let model = AppModel.shared

    var body: some Scene {
        Window("Pixel Frame", id: "main") {
            ContentView()
                .environmentObject(model)
        }
        .defaultSize(width: 1100, height: 700)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Add Images or Folders…") { model.presentOpenPanel() }
                    .keyboardShortcut("o")
            }
            CommandMenu("Slideshow") {
                Button("Play / Pause") { model.playing.toggle() }
                    .keyboardShortcut("p", modifiers: [.command, .option])
                Button("Next Image") { model.next() }
                    .keyboardShortcut("]", modifiers: .command)
                Button("Previous Image") { model.previous() }
                    .keyboardShortcut("[", modifiers: .command)
                Divider()
                Button("Next Image as Wallpaper") { model.nextWallpaper() }
                    .keyboardShortcut("w", modifiers: [.command, .shift])
                Button("Set Current Image as Wallpaper") { model.applyWallpaper() }
                Divider()
                Button("Show Full Screen Pixel Display") { model.enterPresentation() }
                    .keyboardShortcut("f", modifiers: [.command, .shift])
            }
        }
    }
}

/// Shown when the menu-bar icon is clicked: external monitor volume slider.
struct VolumePopover: View {
    var onNext: () -> Void
    @StateObject private var state = VolumeState()

    var body: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "speaker.fill")
                Slider(value: $state.volume, in: 0...100, step: 1)
                    .frame(width: 160)
                Image(systemName: "speaker.wave.3.fill")
                Text("\(Int(state.volume))%").monospacedDigit().frame(width: 40, alignment: .trailing)
            }
            if state.failed {
                Text("No external monitor accepted the volume command.").font(.caption).foregroundStyle(.secondary)
            }
            Divider()
            Button("Next Image as Wallpaper", action: onNext).buttonStyle(.link)
        }
        .padding(14)
    }
}

final class VolumeState: ObservableObject {
    @Published var failed = false
    @Published var volume = Double(MonitorVolume.currentLevel()) {
        didSet { failed = MonitorVolume.set(Int(volume)) == nil }
    }
}
