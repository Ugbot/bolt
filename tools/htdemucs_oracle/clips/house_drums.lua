use_bpm(124)
live_loop("kick", function() track(0) drum_pattern("x...x...x...x...", "bd_haus", {amp = 0.9}) end)
live_loop("hats", function() track(1) drum_pattern("..x...x...x...xx", "hat_tap", {amp = 0.5}) end)
live_loop("clap", function() track(2) drum_pattern("....x.......x...", "perc_snap", {amp = 0.7}) end)
