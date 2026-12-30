"""Comprehensive CPU-only unit tests for `scopefork` v1 (no GPU or HF weights required)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import (
    assert_zero_overlap,
    build_records_from_annotations,
    build_synthetic_smoke_bundle,
    partition_manifest,
    save_manifest,
    load_manifest,
)
from src.masks import (
    ViewTokenLayout,
    build_block_all_exact_crop_R_schedule,
    build_causal_additive_bias,
    build_excl_diag_schedule,
    build_lwrs_schedule,
    map_local_to_global_indices,
    numpy_causal_attention_ref,
    replace_attention_mask_arg,
)
from src.prompts import (
    EXCL_PREFIX_EXCLUDE,
    EXCL_PREFIX_PLACEBO,
    build_crop_R_parts,
    build_dual_CF_parts,
    build_order_swap_parts,
    extract_unary_query,
    is_relational_or_superlative,
)
from src.utils import (
    append_jsonl,
    assert_crop_identical,
    bbox_to_token_sets,
    blur_boxes_preserving_crop,
    blur_matched_area_distractor,
    box_iou,
    cluster_delta_bootstrap_ci,
    cluster_paired_bootstrap_ci,
    compute_continuous_leak_ci,
    compute_delta_fpr_at_tpr,
    compute_matched_tpr_threshold,
    compute_pair_accuracy,
    compute_r_axes,
    compute_roc_auc,
    compute_vit_share,
    exact_sign_test,
    fork_score,
    load_config,
    load_jsonl_resume,
    match_distractor_box_area,
    write_checksums,
)


class TestConfigAndPrompts(unittest.TestCase):
    def test_load_default_config(self) -> None:
        cfg = load_config(ROOT / "configs" / "default.yaml")
        self.assertEqual(cfg["seed"], 0)
        self.assertEqual(cfg["verification"]["target_tpr"], 0.80)
        self.assertEqual(len(cfg["lwrs"]["window_starts_28"]), 6)
        self.assertEqual(cfg["lwrs"]["finetune_betas"], [2.0, 4.0])
        self.assertEqual(cfg["gates"]["g0_min_pairs"], 400)
        self.assertEqual(cfg["gates"]["g2_block_all_min_agree"], 0.995)

    def test_unary_parser_strips_positional_and_superlative(self) -> None:
        self.assertEqual(extract_unary_query("the leftmost red shirt man"), "red shirt man")
        self.assertEqual(extract_unary_query("tallest woman on the far right side"), "woman")
        self.assertEqual(extract_unary_query("blue car next to the tree"), "blue car")
        # Edge cases caught in Claude Round 3 audit:
        self.assertEqual(extract_unary_query("second from left"), "")
        self.assertEqual(extract_unary_query("tallest"), "")
        self.assertEqual(extract_unary_query("person left of the woman"), "person")
        self.assertTrue(is_relational_or_superlative("the leftmost red circle"))
        self.assertFalse(is_relational_or_superlative("red circle"))

    def test_prompt_styles_match_mloc_unary(self) -> None:
        im_c = Image.new("RGB", (64, 64), (255, 0, 0))
        im_g = Image.new("RGB", (128, 128), (0, 255, 0))
        for ps, expected in [("match", "marked candidate crop"), ("mloc", "this zoomed image"), ("unary", "clearly visible in this image")]:
            txt = build_dual_CF_parts(im_c, im_g, "red cup", prompt_style=ps)[-1][1]
            self.assertIn(expected, str(txt))

    def test_referent_binding_2x2_and_excl_placebo(self) -> None:
        im_c = Image.new("RGB", (64, 64), (255, 0, 0))
        im_g = Image.new("RGB", (128, 128), (0, 255, 0))
        p_match = str(build_order_swap_parts(im_g, im_c, "flag", prompt_style="match")[-1][1])
        p_mloc = str(build_order_swap_parts(im_g, im_c, "flag", prompt_style="mloc")[-1][1])
        p_swap1 = str(build_order_swap_parts(im_g, im_c, "flag", prompt_style="swap1")[-1][1])
        p_swap2 = str(build_order_swap_parts(im_g, im_c, "flag", prompt_style="swap2")[-1][1])
        p_excl = str(build_order_swap_parts(im_g, im_c, "flag", excl_variant="exclude", prompt_style="mloc")[-1][1])
        p_plac = str(build_order_swap_parts(im_g, im_c, "flag", excl_variant="placebo", prompt_style="mloc")[-1][1])
        self.assertEqual(p_match, "Does the marked candidate crop match the target 'flag'? Answer Yes or No.")
        self.assertEqual(p_mloc, "Does this zoomed image clearly show the specific 'flag'? Answer Yes or No.")
        self.assertEqual(p_swap1, "Does this zoomed image match the target 'flag'? Answer Yes or No.")
        self.assertEqual(p_swap2, "Does the marked candidate crop clearly show the specific 'flag'? Answer Yes or No.")
        self.assertTrue(p_excl.startswith(EXCL_PREFIX_EXCLUDE + "\n") and p_excl.endswith(p_mloc))
        self.assertTrue(p_plac.startswith(EXCL_PREFIX_PLACEBO + "\n") and p_plac.endswith(p_mloc))

    def test_excl_placebo_word_length_matched(self) -> None:
        # Exclude prefix and length-matched placebo must match word count exactly
        self.assertEqual(len(EXCL_PREFIX_EXCLUDE.split()), len(EXCL_PREFIX_PLACEBO.split()))
        self.assertNotIn("ignore", EXCL_PREFIX_PLACEBO.lower())
        self.assertNotIn("full image", EXCL_PREFIX_PLACEBO.lower())

    def test_canonical_orderings(self) -> None:
        im_c = Image.new("RGB", (64, 64), (255, 0, 0))
        im_g = Image.new("RGB", (128, 128), (0, 255, 0))
        cf = build_dual_CF_parts(im_c, im_g, "leftmost red circle")
        gf = build_order_swap_parts(im_g, im_c, "leftmost red circle")
        cr = build_crop_R_parts(im_c, "leftmost red circle")
        self.assertIs(cf[1][1], im_c)
        self.assertIs(cf[3][1], im_g)
        self.assertIs(gf[1][1], im_g)
        self.assertIs(gf[3][1], im_c)
        self.assertIs(cr[1][1], im_c)


class TestGeometryAndBlurControls(unittest.TestCase):
    def test_bbox_to_token_sets_partition(self) -> None:
        inside, exterior = bbox_to_token_sets([100, 100, 200, 200], (400, 400), (8, 8))
        self.assertTrue(len(inside) > 0)
        self.assertTrue(len(exterior) > 0)
        self.assertEqual(set(inside).intersection(set(exterior)), set())
        self.assertEqual(sorted(inside + exterior), list(range(64)))

    def test_blur_preserves_crop_pixels_bit_identical(self) -> None:
        img = Image.new("RGB", (320, 240), (120, 150, 180))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 80, 80], fill=(255, 0, 0))
        draw.rectangle([200, 20, 260, 80], fill=(0, 255, 0))
        draw.rectangle([200, 150, 260, 210], fill=(0, 0, 255))

        cand = [20, 20, 80, 80]
        gt_img, gt_area = blur_boxes_preserving_crop(img, [[200, 20, 260, 80]], preserve_box=cand, radius=8.0)
        dist_img, dist_area = blur_matched_area_distractor(
            img,
            distractor_box=[200, 150, 240, 190],  # intentionally smaller raw box -> center-scaled to match GT!
            target_area_px=gt_area * 320 * 240,
            preserve_box=cand,
            gt_boxes=[[200, 20, 260, 80]],
            radius=8.0,
        )
        assert_crop_identical(gt_img, dist_img, cand)
        # GT box must stay unblurred in dist_img
        assert_crop_identical(img, dist_img, [200, 20, 260, 80])
        self.assertLess(abs(gt_area - dist_area), 0.005)

    def test_assert_crop_identical_catches_tampering(self) -> None:
        a = Image.new("RGB", (100, 100), (0, 0, 0))
        b = Image.new("RGB", (100, 100), (0, 0, 0))
        b.putpixel((25, 25), (255, 255, 255))
        with self.assertRaises(AssertionError):
            assert_crop_identical(a, b, [10, 10, 40, 40])

    def test_match_distractor_box_area(self) -> None:
        gt = [0, 0, 100, 100]       # area 10000
        cand = [200, 0, 250, 50]    # disjoint
        small_d = [300, 300, 320, 320]  # area 400
        matched_d = [300, 0, 400, 100]  # area 10000
        overlap_gt = [50, 50, 150, 150] # overlaps gt -> must reject!
        chosen = match_distractor_box_area([gt], cand, [overlap_gt, small_d, matched_d], (500, 500))
        self.assertEqual(chosen, [300.0, 0.0, 400.0, 100.0])
        self.assertEqual(box_iou(chosen, gt), 0.0)
        self.assertEqual(box_iou(chosen, cand), 0.0)


class TestAttentionMasksAndEquivalence(unittest.TestCase):
    def test_block_all_matches_crop_R_in_numpy_attention(self) -> None:
        rng = np.random.default_rng(42)
        # Dual sequence: [S(2), C(4), v_end(1), G_hdr(2), G(6), v_end(1), R(3)] -> len=19
        # Crop sequence: [S(2), C(4), v_end(1), R(3)] -> len=10
        lay_dual = ViewTokenLayout(
            seq_len=19,
            image_spans=[(2, 6), (9, 15)],
            post_image_tokens=[16, 17, 18],
            image_block_ends=[7, 16],
        )
        sched = build_block_all_exact_crop_R_schedule(num_layers=4, layout=lay_dual)
        self.assertEqual(sorted(sched.keys()), [0, 1, 2, 3])

        q = rng.normal(size=(1, 2, 19, 8)).astype(np.float32)
        k = rng.normal(size=(1, 2, 19, 8)).astype(np.float32)
        v = rng.normal(size=(1, 2, 19, 8)).astype(np.float32)

        # Compact crop_R tensors keep C's v_end (idx 6) and skip indices 7..15
        keep = [0, 1, 2, 3, 4, 5, 6, 16, 17, 18]
        out_crop, _ = numpy_causal_attention_ref(q[:, :, keep], k[:, :, keep], v[:, :, keep], bias_2d=None)
        out_dual_masked, probs_dual = numpy_causal_attention_ref(q, k, v, bias_2d=sched[0])

        # Post-image token outputs MUST match crop_R identically!
        np.testing.assert_allclose(out_dual_masked[:, :, 16:19], out_crop[:, :, 7:10], atol=1e-5)
        # Zero attention weight from T to [G_hdr, G, G_v_end]
        self.assertAlmostEqual(float(probs_dual[:, :, 16:19, 7:16].sum()), 0.0, places=6)
        self.assertTrue(np.isfinite(out_dual_masked).all())

    def test_lwrs_window_and_soft_beta(self) -> None:
        lay = ViewTokenLayout(seq_len=16, image_spans=[(2, 6), (7, 13)], post_image_tokens=[13, 14, 15])
        sched_inf = build_lwrs_schedule(28, lay, exterior_local_indices=[0, 1, 4, 5], window_layers=[8, 9, 10, 11], beta=1e9)
        self.assertEqual(sorted(sched_inf.keys()), [8, 9, 10, 11])
        self.assertNotIn(7, sched_inf)
        e_abs = map_local_to_global_indices([0, 1, 4, 5], lay.global_span)
        for qi in lay.post_image_tokens:
            for ki in e_abs:
                self.assertLess(float(sched_inf[8][qi, ki]), -1e8)

        sched_soft = build_lwrs_schedule(28, lay, exterior_local_indices=[0, 1], window_layers=[8], beta=2.5)
        self.assertAlmostEqual(float(sched_soft[8][13, 7]), -2.5, places=5)
        self.assertAlmostEqual(float(sched_soft[8][13, 9]), 0.0, places=5)

    def test_excl_diag_3x3_schedules(self) -> None:
        lay = ViewTokenLayout(seq_len=18, image_spans=[(2, 6), (7, 12)], post_image_tokens=[12, 13, 14, 15, 16, 17])
        s_none = build_excl_diag_schedule(4, lay, [0, 2], "none")
        s_te = build_excl_diag_schedule(4, lay, [0, 2], "T_to_E")
        s_ee = build_excl_diag_schedule(4, lay, [0, 2], "excl_to_E", excl_clause_indices=[12, 13])
        self.assertEqual(s_none, {})
        # T_to_E blocks token 15 -> 7; excl_to_E leaves token 15 -> 7 unmasked
        self.assertLess(float(s_te[0][15, 7]), -1e8)
        self.assertLess(float(s_ee[0][12, 7]), -1e8)
        self.assertAlmostEqual(float(s_ee[0][15, 7]), 0.0, places=5)

    def test_all_masked_row_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_causal_additive_bias(seq_len=3, query_indices=[0], blocked_key_indices=[0], beta=1e9)

    def test_replace_attention_mask_arg_tensor_and_dict(self) -> None:
        sentinel = object()
        # Tensor / None mask case
        out_t = replace_attention_mask_arg({"attention_mask": "old", "x": 1}, sentinel)
        self.assertIs(out_t["attention_mask"], sentinel)
        self.assertEqual(out_t["x"], 1)
        # transformers 5.x dict mask case
        out_d = replace_attention_mask_arg({"attention_mask": {"full_attention": "old", "sliding_attention": "old2"}}, sentinel)
        self.assertIsInstance(out_d["attention_mask"], dict)
        self.assertIs(out_d["attention_mask"]["full_attention"], sentinel)
        self.assertIs(out_d["attention_mask"]["sliding_attention"], sentinel)


class TestMetricsAndStats(unittest.TestCase):
    def test_vit_share_shapley_extremes(self) -> None:
        # Pure ViT leakage: swapping E does nothing, swapping I changes everything -> share = 1.0
        self.assertAlmostEqual(compute_vit_share(0.40, 0.10, 0.40, 0.10), 1.0, places=6)
        # Pure LLM exterior leakage: swapping I does nothing, swapping E changes everything -> share = 0.0
        self.assertAlmostEqual(compute_vit_share(0.40, 0.40, 0.10, 0.10), 0.0, places=6)
        # Exact 50/50 additive split
        self.assertAlmostEqual(compute_vit_share(0.50, 0.30, 0.30, 0.10), 0.5, places=6)

    def test_delta_fpr_at_tpr_and_r_axes(self) -> None:
        pos = [1.0, 2.0, 3.0, 4.0, 5.0]  # 80% TPR -> tau = 2.0
        self.assertAlmostEqual(compute_matched_tpr_threshold(pos, 0.80), 2.0)
        d = compute_delta_fpr_at_tpr(pos, neg_dist_scores=[0.0, 2.5, 3.0, 4.0], neg_gt_scores=[0.0, 1.0, 1.5, 3.0], target_tpr=0.80)
        self.assertAlmostEqual(d["fpr_dist"], 0.75)
        self.assertAlmostEqual(d["fpr_gt"], 0.25)
        self.assertAlmostEqual(d["delta"], 0.50)

        axes = compute_r_axes(delta_m=0.10, delta_dual=0.50, a_m=0.80, a_crop=0.50, a_dual=0.90)
        self.assertAlmostEqual(axes["R_leak"], 0.80)
        self.assertAlmostEqual(axes["R_ctx"], 0.75)
        self.assertAlmostEqual(axes["R_sum"], 1.55)

    def test_pair_accuracy_ties_and_fork_scores(self) -> None:
        self.assertAlmostEqual(compute_pair_accuracy([2.0, 1.0, 0.0], [1.0, 1.0, 1.0]), 0.5)
        self.assertLess(fork_score(-5.0, 5.0, mode="poe"), fork_score(5.0, 5.0, mode="poe"))
        self.assertEqual(fork_score(-2.0, 3.0, mode="min"), -2.0)
        self.assertAlmostEqual(fork_score(0.0, 4.0, mode="linear", lam=0.25), 3.0)
        self.assertAlmostEqual(compute_roc_auc([3.0, 4.0], [1.0, 2.0]), 1.0)

    def test_bootstrap_and_sign_test(self) -> None:
        ci = cluster_paired_bootstrap_ci([1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0], ["a", "a", "b", "b", "c", "c"], n_resamples=500, seed=0)
        self.assertAlmostEqual(ci["mean"], 1.0)
        self.assertAlmostEqual(ci["ci_lo"], 1.0)
        self.assertEqual(ci["n_clusters"], 3)
        dci = cluster_delta_bootstrap_ci([2.0, 3.0], [3.0, 3.0], [0.0, 0.0], None, None, ["a", "b"], target_tpr=0.50, n_resamples=200, seed=0)
        self.assertAlmostEqual(dci["mean"], 1.0)
        cont = compute_continuous_leak_ci([2.0, 4.0], [0.0, 1.0], ["a", "b"], n_resamples=200, seed=0)
        self.assertAlmostEqual(cont["mean"], 2.5)
        self.assertLess(exact_sign_test(20, 0), 1e-5)

    def test_expanded_crop_disjointness_nu_and_ctx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            img_p = t / "im.png"
            Image.new("RGB", (400, 400), (200, 200, 200)).save(img_p)
            anns = [
                {
                    "image_id": "200",
                    "image_path": str(img_p),
                    "img_wh": [400, 400],
                    "expr": "person on the left",
                    "category": "person",
                    "gt_box": [10, 10, 80, 150],
                    "all_boxes": [
                        {"box": [10, 10, 80, 150], "category": "person"},
                        {"box": [95, 10, 160, 150], "category": "person"},   # unexpanded IoU=0, EXPANDED touches GT -> must reject!
                        {"box": [95, 20, 150, 100], "category": "dog"},     # unexpanded IoU=0, EXPANDED touches GT -> must reject!
                        {"box": [220, 20, 300, 150], "category": "person"}, # clean CTX_neg
                        {"box": [220, 220, 300, 350], "category": "dog"},   # clean N_u
                        {"box": [10, 220, 100, 350], "category": "chair"},  # clean distractor
                    ],
                }
            ]
            recs = build_records_from_annotations("refcoco", anns, excluded_ids=set(), seed=0)
            parts = partition_manifest(recs)
            self.assertEqual(len(parts["CTX"]), 1)
            self.assertEqual(parts["CTX"][0][1].candidate_box, [220.0, 20.0, 300.0, 150.0])
            self.assertEqual(len(parts["N_u"]), 1)
            self.assertIn(
                parts["N_u"][0].candidate_box,
                [[220.0, 220.0, 300.0, 350.0], [10.0, 220.0, 100.0, 350.0]],
            )
            self.assertNotEqual(parts["N_u"][0].candidate_box, [95.0, 20.0, 150.0, 100.0])


class TestDatasetsAndIO(unittest.TestCase):
    def test_strict_dedup_and_manifest_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            img_p = t / "im.png"
            Image.new("RGB", (400, 400), (200, 200, 200)).save(img_p)
            anns = [
                {
                    "image_id": "100",
                    "image_path": str(img_p),
                    "img_wh": [400, 400],
                    "expr": "the leftmost person",
                    "category": "person",
                    "gt_box": [10, 10, 80, 150],
                    "all_boxes": [
                        {"box": [10, 10, 80, 150], "category": "person"},
                        {"box": [200, 10, 270, 150], "category": "person"},
                        {"box": [200, 220, 270, 360], "category": "dog"},
                        {"box": [10, 220, 80, 360], "category": "chair"},
                    ],
                },
                {
                    "image_id": "999",  # Excluded!
                    "image_path": str(img_p),
                    "img_wh": [400, 400],
                    "expr": "the leftmost cat",
                    "category": "cat",
                    "gt_box": [10, 10, 80, 80],
                    "all_boxes": [{"box": [200, 200, 270, 270], "category": "cat"}],
                },
            ]
            recs = build_records_from_annotations("refcoco", anns, excluded_ids={"999"}, seed=0)
            self.assertTrue(all(r.image_id != "999" for r in recs))
            assert_zero_overlap(recs, {"999"}, "refcoco")
            parts = partition_manifest(recs)
            self.assertEqual(len(parts["CTX"]), 1)
            self.assertEqual(len(parts["N_u"]), 1)

            mp = save_manifest(recs, t / "m.json")
            reloaded = load_manifest(mp)
            self.assertEqual(len(reloaded), len(recs))
            cs = write_checksums(t, [mp])
            self.assertTrue(cs.exists() and len(cs.read_text()) > 64)

    def test_synthetic_smoke_and_jsonl_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            syn = build_synthetic_smoke_bundle(t / "syn")
            parts = partition_manifest(syn)
            self.assertEqual(len(parts["P"]), 1)
            self.assertEqual(len(parts["CTX"]), 1)
            self.assertEqual(len(parts["N_u"]), 1)

            jl = t / "log.jsonl"
            append_jsonl(jl, {"row_key": "k1", "score": 1.25})
            append_jsonl(jl, {"row_key": "k2", "score": -0.5})
            res = load_jsonl_resume(jl, key_field="row_key")
            self.assertEqual(set(res.keys()), {"k1", "k2"})
            self.assertAlmostEqual(res["k1"]["score"], 1.25)


class TestOracleRoiFeasibility(unittest.TestCase):
    def test_deterministic_shuffle_and_strip_prefix(self) -> None:
        from scripts.run_oracle_roi_feasibility import deterministic_shuffle_options, strip_option_prefix
        opts = ["(A) red", "B. blue", "C) green", "D: yellow"]
        s1, g1 = deterministic_shuffle_options(opts, "0-direct_attributes-sa_1")
        s2, g2 = deterministic_shuffle_options(opts, "0-direct_attributes-sa_1")
        self.assertEqual((s1, g1), (s2, g2))
        self.assertEqual(s1["ABCD".index(g1)], "(A) red")
        self.assertEqual(strip_option_prefix("(A) red"), "red")
        self.assertEqual(strip_option_prefix("C) green"), "green")

    def test_format_box_labeled_draw_and_budget_split(self) -> None:
        from scripts.run_oracle_roi_feasibility import (
            VSTAR_ARMS, build_arm_parts, draw_labeled_boxes, format_box_1000, split_crop_token_budget,
        )
        self.assertEqual(format_box_1000([50, 100, 250, 400], (1000, 1000)), "[50, 100, 250, 400]")
        self.assertEqual(split_crop_token_budget(1024, 1), 1024)
        self.assertEqual(split_crop_token_budget(1024, 2), 512)
        self.assertEqual(split_crop_token_budget(1024, 3), 341)
        im = Image.new("RGB", (400, 300), (120, 120, 120))
        vis = draw_labeled_boxes(im, [[10, 10, 80, 80], [200, 150, 320, 260]])
        self.assertEqual(vis.size, im.size)
        self.assertFalse(np.array_equal(np.asarray(vis), np.asarray(im)))
        for arm in VSTAR_ARMS:
            parts = build_arm_parts(
                arm, im, "Which object is left?", ["cat", "dog", "car", "tree"],
                [[10, 10, 80, 80], [200, 150, 320, 260]], ["cat", "dog"],
                [[12, 12, 78, 78], [205, 155, 315, 255]],
            )
            self.assertTrue(len(parts) >= 2)
            # Zero global images on oracle_crops_only_coords (2 GT boxes -> exactly 2 images)
            n_imgs = sum(1 for k, _ in parts if k == "img")
            if arm == "oracle_crops_only_coords":
                self.assertEqual(n_imgs, 2)
            elif arm in ("oracle_separate_labeled", "gtc_all_separate_labeled"):
                self.assertEqual(n_imgs, 3)

    def test_clustered_ci_and_circular_eval(self) -> None:
        from scripts.run_oracle_roi_feasibility import clustered_paired_acc_ci, compute_circular_eval
        ci = clustered_paired_acc_ci([1, 1, 1, 0, 1, 1], [0, 0, 1, 0, 0, 1], [0, 0, 1, 1, 2, 2], n_resamples=1000, seed=0)
        self.assertAlmostEqual(ci["diff"], 0.5)
        self.assertEqual(ci["n_a_only"], 3)
        self.assertEqual(ci["n_b_only"], 0)
        rows = [
            {"qid": 0, "correct": 1}, {"qid": 0, "correct": 1}, {"qid": 0, "correct": 1}, {"qid": 0, "correct": 1},
            {"qid": 1, "correct": 1}, {"qid": 1, "correct": 1}, {"qid": 1, "correct": 1}, {"qid": 1, "correct": 0},
        ]
        ce = compute_circular_eval(rows)
        self.assertAlmostEqual(ce["row_acc"], 7 / 8)
        self.assertAlmostEqual(ce["circular_eval_acc"], 0.5)
        self.assertEqual(ce["circular_eval_hits"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
