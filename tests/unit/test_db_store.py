from db_store import (
    _decode_points,
    _pop_latest_synced_group,
    _pop_oldest_synced_group,
    get_connection,
    init_db,
    insert_raw_frame,
)


def test_decode_points_rejects_invalid_json_and_non_lists():
    assert _decode_points("not-json") == []
    assert _decode_points('{"x": 1}') == []
    assert _decode_points("[[1, 2, 3]]") == [[1, 2, 3]]


def test_init_db_and_insert_raw_frame(tmp_path):
    db_path = tmp_path / "radar.db"

    init_db(str(db_path))
    insert_raw_frame(str(db_path), node_id=1, timestamp=1.25, frame_number=7, point_cloud=[[1, 2, 3]])

    conn = get_connection(str(db_path))
    rows = conn.execute("SELECT timestamp, frame_number, point_cloud FROM raw_node1").fetchall()
    conn.close()

    assert rows == [(1.25, 7, "[[1, 2, 3]]")]


def test_pop_oldest_synced_group_consumes_matching_frames():
    buffers = {
        1: [{"timestamp": 10.00, "frame_number": 1, "point_cloud": []}],
        2: [{"timestamp": 10.03, "frame_number": 1, "point_cloud": []}],
        3: [{"timestamp": 10.04, "frame_number": 1, "point_cloud": []}],
    }

    group = _pop_oldest_synced_group(buffers, sync_tolerance=0.05)

    assert [node_id for node_id, _ in group] == [1, 2, 3]
    assert all(not node_buffer for node_buffer in buffers.values())


def test_pop_latest_synced_group_drops_backlog_and_returns_freshest_match():
    buffers = {
        1: [
            {"timestamp": 9.00, "frame_number": 1, "point_cloud": []},
            {"timestamp": 10.00, "frame_number": 2, "point_cloud": []},
        ],
        2: [
            {"timestamp": 9.02, "frame_number": 1, "point_cloud": []},
            {"timestamp": 10.02, "frame_number": 2, "point_cloud": []},
        ],
        3: [
            {"timestamp": 9.04, "frame_number": 1, "point_cloud": []},
            {"timestamp": 10.01, "frame_number": 2, "point_cloud": []},
        ],
    }

    group = _pop_latest_synced_group(buffers, sync_tolerance=0.05)

    assert [frame["frame_number"] for _, frame in group] == [2, 2, 2]
    assert all(not node_buffer for node_buffer in buffers.values())
