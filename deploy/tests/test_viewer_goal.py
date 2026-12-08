"""Exercise map selection and submission in a browser while PNGs are decoding."""
import base64
import threading
from itertools import count
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from deploy.visualization.server import make_server


def test_goal_stays_clickable_during_map_refresh():
    # Click once the first map is visible, then submit during a later image replacement.
    script = """
    const img = document.getElementById('mapImage'), go = document.getElementById('go');
    const viewport = document.getElementById('mapViewport');
    const report = msg => window.webkit.messageHandlers.audit.postMessage(msg);
    let refreshes = 0, submitted = false;
    img.addEventListener('load', () => {
      const rect = viewport.getBoundingClientRect();
      viewport.dispatchEvent(new MouseEvent('click', {
        clientX: rect.left + rect.width/2, clientY: rect.top + rect.height/2
      }));
      if (go.disabled) report('Could not select a goal on the first displayed map');
    }, {once: true});
    new MutationObserver(() => {
      if (!document.getElementById('goalX').value || !document.getElementById('goalY').value) return;
      if (submitted) {
        if (document.getElementById('opResult').textContent === '目标已提交' &&
            document.getElementById('mapStale').style.display === 'block')
          report(go.disabled ? 'ok' : 'Stale map accepted a goal');
        return;
      }
      if (go.disabled) { report('Button disabled during map refresh'); return; }
      if (!img.complete && ++refreshes === 3) { submitted = true; go.click(); }
    }).observe(img, {attributes: true, attributeFilter: ['src']});
    """
    actions = exercise_view(script)
    assert actions == [dict(action='navigate', session_id='browser-test', revision=7,
                            xy=pytest.approx([0., 0.], abs=.05))]


def test_typed_coordinates_and_quit_button():
    actions = exercise_view("""
    const el = id => document.getElementById(id);
    const report = msg => window.webkit.messageHandlers.audit.postMessage(msg);
    const edit = (id, value) => {
      el(id).value = value;
      el(id).dispatchEvent(new Event('input', {bubbles: true}));
    };
    let phase = 0;
    el('mapImage').addEventListener('load', () => {
      if (!phase) {
        edit('goalX', '-1.2345');
        if (!el('go').disabled) return report('Incomplete goal was enabled');
        edit('goalY', '4');
        if (!el('go').disabled || el('goalXY').textContent !== '目标超出当前地图')
          return report('Out-of-bounds goal was enabled');
        edit('goalY', '0');
        if (el('go').disabled) return report('Valid typed goal was disabled');
        el('goalX').dispatchEvent(new KeyboardEvent('keydown', {key:'q', bubbles:true}));
        phase = 1;
      } else if (phase === 1) {
        if (el('goalX').value !== '-1.2345' || el('go').disabled)
          return report('Map refresh changed the typed goal');
        phase = 2;
        el('go').click();
      } else if (phase === 2 && el('mapStale').style.display === 'block') {
        if (!el('go').disabled || el('quit').disabled)
          return report('Invalid stale-map controls');
        phase = 3;
        el('quit').click();
      } else if (phase === 3 && el('opResult').textContent.includes('终止本轮运行')) {
        phase = 4;
        report(el('quit').disabled && el('go').disabled ? 'ok' : 'Controls enabled after quit');
      }
    });
    """)
    assert actions == [dict(action='navigate', session_id='browser-test', revision=7, xy=[-1.2345, 0]),
                       dict(action='q', session_id='browser-test')]


def exercise_view(script):
    gi = pytest.importorskip('gi')
    try:
        gi.require_version('Gtk', '3.0')
        versions = gi.Repository.get_default().enumerate_versions('WebKit2')
        gi.require_version('WebKit2', '4.1' if '4.1' in versions else '4.0')
    except ValueError as exc:
        pytest.skip(str(exc))
    from gi.repository import GLib, Gtk, WebKit2
    if not Gtk.init_check(None)[0]:
        pytest.skip('The browser test needs a display')

    actions = []
    sequence = count()
    projection = dict(image_size=[160, 90], viewport=[0, 0, 160, 90],
                      x_limits=[-2, 2], y_limits=[-2, 2])

    def snapshot():
        pixels = np.full((90, 160, 3), next(sequence) % 256, np.uint8)
        png = base64.b64encode(cv2.imencode('.png', pixels)[1]).decode()
        return dict(session_id='browser-test', session_age=0, operator_enabled=True,
                    operator_revision=7, fps=5, status={}, map=dict(ready=True, frame='experiment',
                    png=png, age=0, stale=bool(actions), projection=projection))

    def submit(action):
        actions.append(action)
        return {'queued': action['action']}

    loop = GLib.MainLoop()
    reports = []

    def receive(_manager, result):
        reports.append(result.get_js_value().to_string())
        loop.quit()

    manager = WebKit2.UserContentManager()
    manager.register_script_message_handler('audit')
    manager.connect('script-message-received::audit', receive)
    manager.add_script(WebKit2.UserScript.new(script, WebKit2.UserContentInjectedFrames.TOP_FRAME,
                                              WebKit2.UserScriptInjectionTime.END, None, None))
    browser = WebKit2.WebView.new_with_user_content_manager(manager)
    window = Gtk.OffscreenWindow()
    window.set_default_size(1160, 900)
    window.add(browser)
    server = make_server(SimpleNamespace(snapshot=snapshot, submit_operator=submit), 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    timeout = GLib.timeout_source_new_seconds(10)
    timeout.set_callback(lambda *_: loop.quit())
    timeout.attach()
    try:
        window.show_all()
        browser.load_uri(f'http://127.0.0.1:{server.server_port}/')
        loop.run()
    finally:
        timeout.destroy()
        window.destroy()
        server.shutdown()
        worker.join()
        server.server_close()
    assert reports == ['ok']
    return actions
