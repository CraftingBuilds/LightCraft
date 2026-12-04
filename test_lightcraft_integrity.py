"""Nonflashing tests for Engine v2.2; no visual playback or strobe rendering."""
import unittest
import tempfile
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
import json
import LightCraft_Engine as lc


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.geometry = self.root / 'static.svg'
        self.geometry.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16" fill="#111"/></svg>')
        self.out = self.root / 'test.mp4'

    def job(self, **kwargs):
        return lc.RenderJob(None, self.out, self.root, 64, 64, **kwargs)

    def test_submodes(self):
        self.assertEqual(lc.parse_submodes('none'), set())
        self.assertEqual(lc.parse_submodes('all'), lc.ALL_SUBMODES)
        self.assertEqual(lc.parse_submodes('breath, harmonic-tilt'), {'breath', 'harmonic_tilt'})
        for text in ('unknown', 'breath,unknown', '', 'none,breath', 'all,unknown', 'echo,'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                lc.parse_submodes(text)
        self.assertEqual(lc.TranceConfig.for_profile('soft', 1, set()).submodes, set())

    def test_timelines(self):
        for bpm in (60, 83.7, 120, 137, 180):
            for opening, closing in ((True, True), (True, False), (False, True), (False, False)):
                for duration in (2., 200.):
                    with self.subTest(bpm=bpm, opening=opening, closing=closing, duration=duration):
                        job = self.job(bpm=bpm, opening_enabled=opening, closing_enabled=closing)
                        d = lc.BreathDirector(bpm, duration, opening=opening, closing=closing)
                        checks = lc.ProtocolEnforcement.validate_timeline(job, d, duration)
                        self.assertEqual(checks['status'], 'pass')
                        self.assertEqual(len(d.schedule), 18 * opening + 4 * closing)
                        if opening:
                            self.assertAlmostEqual(d.open_end, 10 + 4080 / bpm)
                        if closing:
                            self.assertAlmostEqual(d.schedule[-1][1] - d.close_start, 16)
                        if d.close_start > d.open_end and d.duration > d.open_end:
                            t = (d.open_end + min(d.close_start, d.duration)) / 2
                            self.assertEqual(d.at(t).phase, 'unmetered')
                            self.assertEqual(d.at(t).camera_push, 1)
                        self.assertEqual(job.card_duration, 7)

    def test_anchors_and_overlap(self):
        job = self.job(bpm=120, way_open_end_time=90, way_close_time=260)
        d = lc.BreathDirector(120, 300, 90, 260)
        lc.ProtocolEnforcement.validate_timeline(job, d, 300)
        self.assertAlmostEqual(d.open_start, 46)
        self.assertEqual(d.at(90).phase, 'unmetered')
        self.assertEqual(d.at(260).phase, 'inhale')
        self.assertEqual(d.at(276).phase, 'unmetered')
        with self.assertRaises(ValueError):
            lc.BreathDirector(120, 300, 30, 260)
        with self.assertRaises(ValueError):
            lc.BreathDirector(120, 300, 90, 89)

    def test_preflight(self):
        lc.ProtocolEnforcement.validate_job(self.job(safety_limit=False), [self.geometry])
        for job in (self.job(card_duration=6), self.job(force_cpu_encode=True, force_gpu_encode=True), self.job(submodes={'unknown'})):
            with self.assertRaises(ValueError):
                lc.ProtocolEnforcement.validate_job(job, [self.geometry])
        lc.ProtocolEnforcement.validate_job(self.job(card_duration=0, opening_enabled=False, closing_enabled=False), [self.geometry])
        bad = self.job()
        bad.audio_path = self.root / 'missing.wav'
        with self.assertRaises(FileNotFoundError):
            lc.ProtocolEnforcement.validate_job(bad, [self.geometry])
        snapshot = lc.ProtocolEnforcement.snapshot_inputs(self.job(), [self.geometry])
        self.geometry.write_text('modified')
        with self.assertRaises(RuntimeError):
            lc.ProtocolEnforcement.assert_inputs_unchanged(snapshot)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires FFmpeg and FFprobe')
    def test_encoded_media_manifest_and_tamper(self):
        job = self.job(fps=10, card_duration=0, opening_enabled=False, closing_enabled=False, submodes=set())
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=black:s=64x64:r=10:d=1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(self.out)], check=True)
        result = lc.ProtocolEnforcement.verify_media(self.out, job, 1., False)
        self.assertEqual(result['status'], 'pass')
        with self.assertRaises(RuntimeError):
            lc.ProtocolEnforcement.verify_media(self.out, job, 2., False)
        with self.assertRaises(RuntimeError):
            lc.ProtocolEnforcement.verify_media(self.out, job, 1., True)
        d = lc.BreathDirector(120, 1, opening=False, closing=False)
        r = SimpleNamespace(job=job, breath_director=d,
                            cfg=lc.TranceConfig.for_profile('soft', 1, set()),
                            input_snapshot=lc.ProtocolEnforcement.snapshot_inputs(job, [self.geometry]),
                            suppressed_submodes={}, timeline_checks=lc.ProtocolEnforcement.validate_timeline(job, d, 1),
                            analyzer=SimpleNamespace(tempo_detected=False), audio_state=SimpleNamespace(duration_s=1., real_audio=False))
        m = lc.build_production_manifest(r, self.out, result, 'libx264')
        self.assertEqual(m['validation']['photosensitivity']['status'], 'not_assessed')
        mp = lc.manifest_path(self.out)
        mp.write_text(json.dumps(m, allow_nan=False), encoding='utf-8')
        lc.checksum_path(self.out).write_text(f"{lc.sha256_file(self.out)}  {self.out.name}\n{lc.sha256_file(mp)}  {mp.name}\n")
        self.assertEqual(lc.verify_production(self.out)['production_id'], m['production_id'])
        orig = mp.read_bytes()
        mp.write_bytes(orig + b' ')
        with self.assertRaises(ValueError):
            lc.verify_production(self.out)
        mp.write_bytes(orig)
        with self.out.open('ab') as f:
            f.write(b'altered')
        with self.assertRaises(ValueError):
            lc.verify_production(self.out)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires FFmpeg and FFprobe')
    def test_staged_render_publication_with_stub(self):
        # Exercise actual staging/publication/manifest code with static black media.
        # This is NOT a MoviePy compatibility test.
        if not lc.HAS_SVG:
            self.skipTest('SVG stack absent')
        from unittest.mock import patch

        class StaticVideo:
            def __init__(self, callback, duration):
                self.duration = duration
            def write_videofile(self, path, **kwargs):
                subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i',
                                f'color=black:s=64x64:r={kwargs["fps"]}:d={self.duration}',
                                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path], check=True)
            def close(self):
                pass

        job = self.job(fps=10, card_duration=0, opening_enabled=False, closing_enabled=False,
                       submodes=set(), duration_limit=1, force_cpu_encode=True)
        with patch.object(lc, 'HAS_LIBROSA', False), patch.object(lc, 'HAS_MOVIEPY', True), patch.object(lc, 'VideoClip', StaticVideo, create=True):
            renderer = lc.LightCraftRenderer([self.geometry], job)
            renderer.render_video()
        manifest = lc.verify_production(self.out)
        self.assertEqual(manifest['validation']['encoded_media']['status'], 'pass')
        self.assertEqual(manifest['validation']['photosensitivity']['status'], 'not_assessed')
        self.assertFalse(list(self.root.glob('.lightcraft-*')))

    def test_echo_policy(self):
        # Instantiate only, with no output frames or visual playback.
        if not lc.HAS_SVG:
            self.skipTest('SVG stack absent')
        from unittest.mock import patch
        with patch.object(lc, 'HAS_LIBROSA', False):
            for safety in (True, False):
                r = lc.LightCraftRenderer([self.geometry], self.job(safety_limit=safety, submodes={'echo'}, duration_limit=1, opening_enabled=False, closing_enabled=False))
                self.assertEqual('echo' in r.cfg.submodes, not safety)
                self.assertEqual('echo' in r.suppressed_submodes, safety)
                self.assertEqual(r.job.submodes, {'echo'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
