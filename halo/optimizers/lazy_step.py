"""Intentionally empty. (An optimizer step that left each EP layer's expert update to be launched under the next
forward was measured here on gpt-oss-20b at ep8, 8x H200, 1,024 tokens a rank: no gain beyond launch-to-launch noise,
so it was taken out again.)"""
