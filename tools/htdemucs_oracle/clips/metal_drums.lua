use_bpm(110)
live_loop("kick", function() track(0) drum_pattern("x..x..x...x.x...", "bd_tek", {amp = 1.0}) end)
live_loop("snare", function() track(1) drum_pattern("....x.......x...", "sn_dolf", {amp = 0.8}) end)
live_loop("hats", function() track(1) drum_pattern("x.x.x.x.x.x.x.x.", "hat_zild", {amp = 0.3, accent = 0.45}) end)
