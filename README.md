# keyb

keyb is a mouse-driven on-screen keyboard for Linux, inspired by
[Dasher](https://en.wikipedia.org/wiki/Dasher_(software)). Instead of clicking
keys, you steer through boxes to write in the focused application. A local
model predicts the next character: the more likely it is, the larger its box.

## Install and run

On a Linux desktop (Wayland or X11) with Nix installed and flakes enabled:

```bash
nix profile install github:reimeri/keyb
keyb
```

On first launch, keyb downloads the default model, LFM3-1.7B-Base (~1.1 GB).

## Type with the mouse

1. Focus the text field you want to write in. Over the keyboard, **hold the
   left mouse button** to start steering; release it to pause.
2. **Move right to write.** Aim up or down toward the box for your
   next character. As it grows, steer toward the next box inside it.
3. **Move left to undo.** Zooming back past a character removes it
   from the target text field, even after it was typed.

Use the scroll wheel or `+` / `-` to change speed. On the toolbar, **⧉**
uses selected text as prediction context (or the clipboard if nothing is
selected), **⎘** copies your finished text, and **↺** resets the context.
Click **›** to collapse the keyboard and the edge handle to bring it back.
Press `Esc` or click **×** to quit.

If text appears in keyb but not in your application, your desktop may not
support direct typing. On Wayland, the keyboard can still open as a regular
window if an overlay is unavailable. The X11 typing fallback only reaches
X11 and Xwayland applications.

## Preferences

Open the toolbar's sliders to adjust speed, dock side, or keyboard width.
keyb learns the words you type; turn off **Learn my words** to pause learning.

To change prediction style or language preferences, edit
`~/.config/keyb/instructions.txt` (under `$XDG_CONFIG_HOME/keyb/` if set)
and restart keyb. This affects the local language model, not the built-in
predictor. Delete the file and restart to restore the default.

See the [specification](SPEC.md) for advanced configuration and desktop support.
