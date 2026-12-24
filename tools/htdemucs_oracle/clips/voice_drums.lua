use_bpm(90)
live_loop("kick", function() track(0) drum_pattern("x.....x.x.......", "bd_haus", {amp = 0.8}) end)
live_loop("sn", function() track(1) drum_pattern("....x.......x..x", "sn_dub", {amp = 0.6}) end)
live_loop("hh", function() track(2) drum_pattern("x.x.x.x.x.x.x.x.", "hat_tap", {amp = 0.3}) end)
