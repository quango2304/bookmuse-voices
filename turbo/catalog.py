"""The Turbo voices under the app's keys (picked 2026-12-20 by Whisper word errors and pauses on a 10-chunk passage, two
seeds; the owner's ear has the last word).

A preset is one of Turbo's own voices. A clone is made by clone.py from a Vbee clip (nano/vbee_ref.py): variant a is the
clip's first sentences, b 8 s from a later pause, c the clip with its pauses cut to 220 ms (nano/pc.py).
"""

PRESETS = {"tam_an": "thien_tam_duc", "hoang_long": "thien_minh"}
# app key → (Vbee voice code, variant)
CLONES = {
    "hai_dang": ("n_namdinh_male_haichuyen20251209185109485_book_vc", "a"),
    "thu_ha": ("n_hanoi_female_nguyetnga2_book_vc", "b"),
    "dieu_linh": ("n_hanoi_female_thanhphuongmaster_book_vc", "b"),
    "mai_chi": ("n_hanoi_female_mchiensachnoi_book_vc", "a"),
    "dang_khoa": ("hue_male_duyphuong_full_48k-fhg", "a"),
    "van_thanh": ("s_hochiminh_male_phapvan_book_vc", "c"),
    "ba_phuc": ("s_tiengiang_male_giongnamratnambo_story_vc", "b"),
    "trung_hieu": ("s_vinhlong_male_hanhquang20260316220828233_story_vc", "a"),
    "ngoc_han": ("s_hochiminh_female_machvi_story_vc", "b"),
    "bao_tran": ("sg_female_thanhmai_yt_24k-pre", "a"),
}
# Each voice's speed factor to the median pace of the set (the passage's seconds over the median's), applied on the
# audio within 0.9–1.1.
SPEEDS = {"hai_dang": 1.0, "thu_ha": 0.9, "dieu_linh": 0.974, "mai_chi": 0.927, "dang_khoa": 0.929, "van_thanh": 1.033, "ba_phuc": 1.1, "trung_hieu": 1.1, "ngoc_han": 1.1, "bao_tran": 0.959, "tam_an": 1.035, "hoang_long": 0.9}
