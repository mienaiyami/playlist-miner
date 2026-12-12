// Mined playlists panel for JScript Panel 3 (foobar2000 2.x, Default or Columns UI).
//
// Lists the .m3u8 files in the playlist-miner output folder. Click one to open it
// as a foobar playlist of the same name (or switch to it if already open).
// Playlists opened from here are kept in sync: when a file changes (e.g. after
// `mine update`), its playlist is reloaded; when a "~ " file disappears, its
// playlist is closed. Playlists not opened from this panel are never touched.
//
// Panel script (JScript Panel 3 > Configure), with this file's real path:
//   // ==PREPROCESSOR==
//   // @name "Mined playlists"
//   // @import "%fb2k_component_path%helpers.txt"
//   // @import "C:\path\to\playlist-miner\foobar\mined-playlists-panel.js"
//   // ==/PREPROCESSOR==
//
// The folder is a panel property (right-click > Properties): MINED.FOLDER.
// Written in ES5 for JScript Panel's engine.

var FOLDER = window.GetProperty('MINED.FOLDER', '');
var CHECK_SECONDS = 5;
var AUTO_PREFIX = '~ ';

// name -> mtime of the file when this panel last loaded it into foobar.
var loaded = JSON.parse(window.GetProperty('MINED.LOADED', '{}'));
var files = [];  // [{ name, path, mtime }]
var offset = 0;  // first visible row
var hover = -1;
var row_h = 22;
var font = '';
var colours = {};

function save_loaded() {
	window.SetProperty('MINED.LOADED', JSON.stringify(loaded));
}

function playlist_index(name) {
	for (var i = 0; i < plman.PlaylistCount; i++) {
		if (plman.GetPlaylistName(i) == name) return i;
	}
	return -1;
}

function list_files() {
	var out = [];
	if (!utils.IsFolder(FOLDER)) return out;
	utils.ListFiles(FOLDER).toArray().forEach(function (path) {
		var base = path.substring(path.lastIndexOf('\\') + 1);
		if (!/\.m3u8?$/i.test(base)) return;
		out.push({ name: base.replace(/\.m3u8?$/i, ''), path: path, mtime: utils.GetLastModified(path) });
	});
	out.sort(function (a, b) {
		// Your own (kept) playlists first, then the auto "~ " ones.
		var ak = a.name.indexOf(AUTO_PREFIX) == 0, bk = b.name.indexOf(AUTO_PREFIX) == 0;
		if (ak != bk) return ak ? 1 : -1;
		return a.name.toLowerCase() < b.name.toLowerCase() ? -1 : 1;
	});
	return out;
}

// Open (or refresh) the foobar playlist for a file. activate: switch to it.
function load(file, activate) {
	var idx = playlist_index(file.name);
	if (idx == -1) {
		idx = plman.CreatePlaylist(plman.PlaylistCount, file.name);
	} else {
		if (plman.IsPlaylistLocked(idx)) return;
		plman.ClearPlaylist(idx);
	}
	// foobar reads the playlist file itself, resolving its relative paths.
	plman.AddLocations(idx, [file.path]);
	loaded[file.name] = file.mtime;
	save_loaded();
	if (activate) plman.ActivePlaylist = idx;
}

// Reload changed files that are open; close "~ " playlists whose file is gone.
function sync() {
	files = list_files();
	var by_name = {};
	files.forEach(function (f) { by_name[f.name] = f; });
	var changed = false;
	for (var name in loaded) {
		var idx = playlist_index(name);
		var f = by_name[name];
		if (idx == -1) {  // closed by the user: stop tracking it
			delete loaded[name];
			changed = true;
		} else if (!f) {
			if (name.indexOf(AUTO_PREFIX) == 0 && !plman.IsPlaylistLocked(idx)) plman.RemovePlaylist(idx);
			delete loaded[name];
			changed = true;
		} else if (f.mtime != loaded[name]) {
			load(f, false);
		}
	}
	if (changed) save_loaded();
	if (offset > Math.max(0, files.length - visible_rows())) offset = Math.max(0, files.length - visible_rows());
	window.Repaint();
}

function visible_rows() {
	return Math.max(1, Math.floor(window.Height / row_h));
}

function update_style() {
	if (window.IsDefaultUI) {
		font = window.GetFontDUI(FontTypeDUI.playlists) || window.GetFontDUI(FontTypeDUI.defaults);
		colours.text = window.GetColourDUI(ColourTypeDUI.text);
		colours.back = window.GetColourDUI(ColourTypeDUI.background);
		colours.highlight = window.GetColourDUI(ColourTypeDUI.highlight);
		colours.selection = window.GetColourDUI(ColourTypeDUI.selection);
	} else {
		font = window.GetFontCUI(FontTypeCUI.items);
		colours.text = window.GetColourCUI(ColourTypeCUI.text);
		colours.back = window.GetColourCUI(ColourTypeCUI.background);
		colours.highlight = window.GetColourCUI(ColourTypeCUI.active_item_frame);
		colours.selection = window.GetColourCUI(ColourTypeCUI.selection_background);
	}
	if (!font) font = CreateFontString('Segoe UI', 9, false);
	var size = 12;
	try { size = JSON.parse(font).Size || 12; } catch (e) {}
	row_h = Math.round(size * 1.9);
}

function on_paint(gr) {
	gr.Clear(colours.back);
	if (!files.length) {
		var msg = FOLDER ? 'No playlists in ' + FOLDER : 'Set the playlist folder: right-click > Properties > MINED.FOLDER';
		gr.WriteText(msg, font, colours.text, 8, 0, window.Width - 16, row_h, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_WORD_WRAPPING_NO_WRAP);
		return;
	}
	var active = plman.ActivePlaylist >= 0 ? plman.GetPlaylistName(plman.ActivePlaylist) : '';
	var n = Math.min(visible_rows(), files.length - offset);
	for (var r = 0; r < n; r++) {
		var f = files[offset + r];
		var y = r * row_h;
		if (f.name == active) gr.FillRectangle(0, y, window.Width, row_h, colours.selection);
		else if (offset + r == hover) gr.FillRectangle(0, y, window.Width, row_h, RGBA(128, 128, 128, 40));
		// A dot marks playlists that are open in foobar.
		var mark = loaded.hasOwnProperty(f.name) ? '\u2022 ' : '   ';
		var colour = f.name.indexOf(AUTO_PREFIX) == 0 ? colours.text : colours.highlight;
		gr.WriteText(mark + f.name, font, colour, 6, y, window.Width - 12, row_h, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_WORD_WRAPPING_NO_WRAP);
	}
}

function row_at(y) {
	var i = offset + Math.floor(y / row_h);
	return i >= 0 && i < files.length ? i : -1;
}

function on_mouse_lbtn_up(x, y) {
	var i = row_at(y);
	if (i != -1) {
		var f = files[i];
		if (playlist_index(f.name) != -1 && loaded.hasOwnProperty(f.name) && loaded[f.name] == f.mtime) {
			plman.ActivePlaylist = playlist_index(f.name);  // already up to date: just switch
		} else {
			load(f, true);
		}
		window.Repaint();
	}
}

function on_mouse_move(x, y) {
	var i = row_at(y);
	if (i != hover) {
		hover = i;
		window.Repaint();
	}
}

function on_mouse_leave() {
	hover = -1;
	window.Repaint();
}

function on_mouse_wheel(step) {
	offset = Math.max(0, Math.min(files.length - visible_rows(), offset - step * 3));
	window.Repaint();
}

function on_mouse_rbtn_up(x, y) {
	var menu = window.CreatePopupMenu();
	menu.AppendMenuItem(MF_STRING, 1, 'Open all "~ " playlists');
	menu.AppendMenuItem(MF_STRING, 2, 'Open all playlists');
	menu.AppendMenuItem(MF_STRING, 3, 'Refresh now');
	menu.AppendMenuSeparator();
	menu.AppendMenuItem(MF_STRING, 4, 'Close playlists opened from here');
	menu.AppendMenuSeparator();
	menu.AppendMenuItem(MF_STRING, 10, 'Configure panel...');
	var id = menu.TrackPopupMenu(x, y);
	switch (id) {
	case 1:
	case 2:
		files.forEach(function (f) {
			if (id == 2 || f.name.indexOf(AUTO_PREFIX) == 0) load(f, false);
		});
		break;
	case 3:
		sync();
		break;
	case 4:
		for (var name in loaded) {
			var idx = playlist_index(name);
			if (idx != -1 && !plman.IsPlaylistLocked(idx)) plman.RemovePlaylist(idx);
		}
		loaded = {};
		save_loaded();
		break;
	case 10:
		window.ShowConfigure();
		break;
	}
	window.Repaint();
	return true;  // replace the default context menu
}

function on_playlists_changed() {
	window.Repaint();
}

function on_playlist_switch() {
	window.Repaint();
}

function on_colours_changed() {
	update_style();
	window.Repaint();
}

function on_font_changed() {
	update_style();
	window.Repaint();
}

function on_size() {
	sync();
}

update_style();
sync();
window.SetInterval(sync, CHECK_SECONDS * 1000);
