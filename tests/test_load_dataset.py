"""Pruebas de importación aisladas del catálogo del agente."""

import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from src.ingestion.load_dataset import clean_dataframe, load_csv, load_to_sqlite


@pytest.fixture
def studio():
    return {
        "track_id": "5gRcv46AMTrosmTOqrOV3Q",
        "track_name": "Dumb",
        "artists": "Nirvana",
        "track_genre": "alt-rock",
        "duration_ms": 151893,
        "valence": 0.876,
        "energy": 0.395,
        "tempo": 113.589,
        "danceability": 0.697,
        "acousticness": 0.428,
        "instrumentalness": 0.653,
        "popularity": 75,
    }


def test_import_preserves_versions_and_genres(tmp_path, studio):
    live = {
        **studio, "track_id": "725QAOexNLmGZiFMN7U8pF", "duration_ms": 172933,
        "track_genre": "grunge", "tempo": 109.449,
    }
    csv_path = tmp_path / "input.csv"
    db_path = tmp_path / "catalog.db"
    pd.DataFrame([
        studio, live, {**studio, "track_genre": " Alternative "},
        {**studio, "track_genre": "alternative rock"}, studio,
    ]).to_csv(csv_path, index=False)

    load_to_sqlite(clean_dataframe(load_csv(csv_path)), db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("""
            SELECT track_id, spotify_id, duration_ms, track_genre, source
            FROM tracks WHERE artist='Nirvana' AND track_name='Dumb' ORDER BY duration_ms
        """).fetchall() == [
            ("spotify:" + studio["track_id"], studio["track_id"], 151893, "alt-rock", "dataset"),
            ("spotify:" + live["track_id"], live["track_id"], 172933, "grunge", "dataset"),
        ]
        assert conn.execute("""
            SELECT duration_ms, g.track_genre FROM tracks JOIN track_genres g USING(track_id)
            ORDER BY duration_ms, g.track_genre
        """).fetchall() == [(151893, "alt-rock"), (151893, "alternative"), (172933, "grunge")]
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO tracks SELECT * FROM tracks")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO track_genres SELECT * FROM track_genres")


def test_order_independent_identity_and_genres(studio):
    rows = pd.DataFrame([
        {**studio, "track_genre": "alternative", "popularity": 60},
        {**studio, "track_id": "0" * 22},
        studio,
    ])
    original = clean_dataframe(rows).set_index("track_id").sort_index()
    reversed_rows = clean_dataframe(rows.iloc[::-1]).set_index("track_id").sort_index()
    pd.testing.assert_frame_equal(original, reversed_rows)
    assert original.loc["spotify:" + studio["track_id"], "popularity"] == 75


@pytest.mark.parametrize("column", ["track_id", "duration_ms"])
def test_missing_identity_column(tmp_path, studio, column):
    del studio[column]
    path = tmp_path / "missing.csv"
    pd.DataFrame([studio]).to_csv(path, index=False)
    with pytest.raises(SystemExit):
        load_csv(path)


@pytest.mark.parametrize("field,value", [
    ("track_id", "bad-id"), ("artists", "  "), ("track_name", None), ("track_genre", ""),
    ("duration_ms", 0), ("duration_ms", 12.5), ("duration_ms", 2**63),
    ("duration_ms", None), ("tempo", 0), ("tempo", "not-a-number"),
    ("valence", -0.1), ("energy", 1.1), ("acousticness", None),
    ("instrumentalness", -1), ("danceability", 5), ("popularity", 101),
])
def test_bad_row_does_not_contribute_genres_or_hide_valid_row(studio, field, value, capsys):
    invalid = {**studio, "track_genre": "punk", field: value}
    tracks = clean_dataframe(pd.DataFrame([invalid, studio]))
    assert tracks.genres.tolist() == [["alt-rock"]]
    assert "Filas rechazadas: 1" in capsys.readouterr().out


def test_rejections_count_rows_not_errors(tmp_path, studio, capsys):
    path = tmp_path / "input.csv"
    pd.DataFrame([
        {**studio, "tempo": 0},
        {**studio, "tempo": -1},
        {**studio, "artists": "", "track_name": "", "duration_ms": ""},
        {**studio, "track_name": "NA", "track_id": "0" * 22},
    ]).to_csv(path, index=False)
    tracks = clean_dataframe(load_csv(path))
    assert tracks.track_name.tolist() == ["NA"]
    assert tracks.spotify_id.tolist() == ["0" * 22]
    output = capsys.readouterr().out
    assert "Filas rechazadas: 3" in output
    assert "(tempo): 2" in output
    assert "(artist, duration_ms, track_name): 1" in output


def test_existing_destination_is_untouched(tmp_path, studio):
    path = tmp_path / "catalog.db"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError, match="--db"):
        load_to_sqlite(clean_dataframe(pd.DataFrame([studio])), path)
    assert path.read_bytes() == b"original"


def test_no_valid_rows_does_not_create_database(tmp_path, studio):
    path = tmp_path / "empty.db"
    tracks = clean_dataframe(pd.DataFrame([{**studio, "tempo": 0}]))
    with pytest.raises(ValueError, match="No hay grabaciones"):
        load_to_sqlite(tracks, path)
    assert not path.exists()


def test_failed_genre_insert_does_not_publish_partial_database(tmp_path, studio):
    path = tmp_path / "partial.db"
    tracks = clean_dataframe(pd.DataFrame([studio]))
    tracks.at[0, "genres"] = ["rock", "rock"]
    with pytest.raises(sqlite3.IntegrityError):
        load_to_sqlite(tracks, path)
    assert not path.exists()
