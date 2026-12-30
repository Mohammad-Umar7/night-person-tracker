from nightwatch.arid import moving_state, read_split, summarise


def clip(action, speed, frames=60, fps=30, height=100):
    rows = [[n, 50 + speed * height * n / fps, 100, 90 + speed * height * n / fps, 100 + height]
            for n in range(frames)]
    return {"action": action, "fps": fps, "frames": frames, "light": 12.0, "found": frames // 2,
            "tracks": {1: rows, 2: rows[:5]}}


def test_split_file_is_read_and_filtered(tmp_path):
    (tmp_path / "AID11_split1_test.txt").write_text("0\t0\tDrink/Drink_1_1.mp4\n1\t9\tWalk/Walk_2_3.mp4\n")
    assert read_split(tmp_path, "test", ("Walk", "Run")) == [
        (tmp_path / "clips_v1" / "Walk" / "Walk_2_3.mp4", "Walk")]


def test_walk_and_run_are_told_apart():
    assert moving_state(clip("Walk", 0.8)) == "walking"
    assert moving_state(clip("Run", 2.5)) == "running"


def test_a_clip_without_people_counts_as_wrong():
    empty = {**clip("Walk", 0.8), "tracks": {}}
    s = summarise([clip("Walk", 0.8), clip("Run", 2.5), clip("Sit", 0), empty])
    assert s["walk_run_clips"] == 3
    assert s["walk_run_accuracy"] == round(2 / 3, 4)
    assert s["frames_with_person_found"] == 0.5
