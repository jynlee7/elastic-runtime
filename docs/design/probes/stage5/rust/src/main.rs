// Throwaway: a tray-icon status item that reads newline-delimited JSON state from a Unix socket.
use std::{io::{BufRead, BufReader, Write}, os::unix::net::UnixStream, time::{SystemTime, UNIX_EPOCH}};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tray_icon::{TrayIconBuilder, menu::{Menu, MenuEvent, MenuItem}};

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let event_loop = EventLoopBuilder::<serde_json::Value>::with_user_event().build();
    let proxy = event_loop.create_proxy();
    let stream = UnixStream::connect(&path).unwrap();
    let mut writer = stream.try_clone().unwrap();
    std::thread::spawn(move || {
        for line in BufReader::new(stream).lines() {
            let _ = proxy.send_event(serde_json::from_str(&line.unwrap()).unwrap());
        }
    });
    let menu = Menu::new();
    let info = MenuItem::new("Not connected", false, None);
    let pause = MenuItem::new("Pause resizing", true, None);
    menu.append_items(&[&info, &pause]).unwrap();
    let mut tray = None;
    let mut paused = false;
    let mut auto_sent = false;
    let auto = std::env::var("AUTOPAUSE").is_ok();
    let start = std::time::Instant::now();
    event_loop.run(move |event, _, flow| {
        *flow = ControlFlow::WaitUntil(std::time::Instant::now() + std::time::Duration::from_millis(100));
        if tray.is_none() {
            tray = Some(TrayIconBuilder::new().with_menu(Box::new(menu.clone())).with_title("–").build().unwrap());
        }
        if let Ok(e) = MenuEvent::receiver().try_recv() {
            if e.id == pause.id() { writeln!(writer, "{{\"pause\":{}}}", !paused).unwrap(); }
        }
        if auto && !auto_sent && start.elapsed().as_secs() >= 2 {
            writeln!(writer, "{{\"pause\":true}}").unwrap(); auto_sent = true;
        }
        if let tao::event::Event::UserEvent(s) = event {
            let gib = s["budget"].as_f64().unwrap() / 1073741824.0;
            paused = s["paused"].as_bool().unwrap();
            tray.as_ref().unwrap().set_title(Some(format!("{gib:.1}G{}", if paused { " ⏸" } else { "" })));
            info.set_text(format!("Budget {gib:.1} GiB, pressure {}", s["pressure"]));
            pause.set_text(if paused { "Resume resizing" } else { "Pause resizing" });
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
            println!("seq {} applied, lag {:.2} ms, paused {}", s["seq"], (now - s["at"].as_f64().unwrap()) * 1000.0, paused);
        }
    });
}
