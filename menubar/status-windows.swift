// Prints the status-level (layer 25) windows owned by the given pid, one per line.
import CoreGraphics
import Foundation

let pid = Int32(CommandLine.arguments[1])!
let windows = CGWindowListCopyWindowInfo([.optionAll], kCGNullWindowID) as? [[String: Any]] ?? []
for w in windows where (w[kCGWindowOwnerPID as String] as? Int32) == pid && (w[kCGWindowLayer as String] as? Int) == 25 {
    print("status window", w[kCGWindowBounds as String] ?? "", "onscreen", w[kCGWindowIsOnscreen as String] ?? false)
}
