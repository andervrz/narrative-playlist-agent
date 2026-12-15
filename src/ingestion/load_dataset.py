"""
ingestion/load_dataset.py — narrative-playlist-agent
Lee el CSV de Kaggle, lo limpia y lo carga en SQLite con índices.
Script de una sola ejecución — no forma parte del agent loop.

Uso:
    python src/ingestion/load_dataset.py --db data/db/catalog.db
    python src/ingestion/load_dataset.py --csv data/raw/mi_archivo.csv --db data/db/nuevo.db
    python src/ingestion/load_dataset.py --verify-only
"""

import argparse
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pydantic import ValidationError
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.schemas.models import CatalogTrack

console = Console()

# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "db" / "tracks.db"

# Columnas que necesita el agente (subset del dataset de Kaggle)
REQUIRED_COLUMNS = [
    "track_id", "duration_ms", "track_name", "artists", "track_genre",
    "valence", "energy", "danceability",
    "acousticness", "instrumentalness", "tempo", "popularity"
]

EXTRA_FEATURES = ("danceability", "acousticness", "instrumentalness")

# Géneros a normalizar: reemplazos conocidos
GENRE_NORMALIZATIONS = {
    "hip-hop": "hip-hop",
    "hip_hop": "hip-hop",
    "r&b": "r-and-b",
    "r-n-b": "r-and-b",
    "rnb": "r-and-b",
    "k-pop": "k-pop",
    "k_pop": "k-pop",
    "alt-rock": "alt-rock",
    "alternative rock": "alt-rock",
}


# ─────────────────────────────────────────────
# PASO 1: CARGA DEL CSV
# ─────────────────────────────────────────────

def load_csv(csv_path: Path) -> pd.DataFrame:
    """Carga el CSV y valida que las columnas requeridas existan."""
    console.rule("[bold blue]PASO 1 — Carga del CSV[/bold blue]")

    if not csv_path.exists():
        console.print(f"\n[red]❌ Archivo no encontrado:[/red] {csv_path}")
        console.print("\n[yellow]📥 Descarga el dataset aquí:[/yellow]")
        console.print("   https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset")
        console.print(f"\n   Luego colócalo en: [cyan]{DEFAULT_CSV_PATH}[/cyan]")
        sys.exit(1)

    console.print(f"[green]✓[/green] Leyendo {csv_path}...")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Cargando CSV...", total=None)
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        progress.update(task, description=f"CSV cargado: {len(df):,} filas")

    console.print(f"[green]✓[/green] {len(df):,} registros cargados")
    console.print(f"[green]✓[/green] Columnas disponibles: {list(df.columns)}\n")

    # Validar columnas requeridas
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        console.print(f"[red]❌ Columnas faltantes en el CSV:[/red] {missing}")
        console.print("[yellow]Verifica que estás usando el dataset correcto de Kaggle.[/yellow]")
        sys.exit(1)

    console.print("[green]✓[/green] Todas las columnas requeridas presentes\n")
    return df


# ─────────────────────────────────────────────
# PASO 2: LIMPIEZA DE DATOS
# ─────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Valida cada fila antes de agrupar grabaciones y sus géneros."""
    console.rule("[bold blue]PASO 2 — Limpieza de datos[/bold blue]")
    df = df[REQUIRED_COLUMNS].copy()
    for col in ("valence", "energy", "tempo", "popularity", *EXTRA_FEATURES):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    df["track_genre"] = (
        df["track_genre"].astype("string").str.strip().str.lower().replace(GENRE_NORMALIZATIONS)
    )
    tracks = {}
    rejected = Counter()
    for row in df.itertuples(index=False):
        extras = {key: getattr(row, key) for key in EXTRA_FEATURES}
        invalid = [key for key, value in extras.items() if not 0 <= value <= 1]
        if not 0 <= row.popularity <= 100 or row.popularity % 1:
            invalid.append("popularity")

        duration = row.duration_ms
        if isinstance(duration, str):
            duration = duration.strip()
        if (
            isinstance(duration, str) and duration.isdecimal() and len(duration) <= 19
        ) or (isinstance(duration, float) and duration.is_integer()):
            duration = int(duration)
        if isinstance(duration, int) and duration > 2**63 - 1:
            invalid.append("duration_ms")
        spotify_id = row.track_id.strip() if isinstance(row.track_id, str) else ""
        try:
            track = CatalogTrack(
                schema_version=1, source="dataset", track_id=f"spotify:{spotify_id}",
                spotify_id=spotify_id, track_name=row.track_name, artist=row.artists,
                genre=row.track_genre, duration_ms=duration, valence=row.valence,
                energy=row.energy, tempo=row.tempo,
            )
        except ValidationError as exc:
            invalid.extend(err["loc"][0] if err["loc"] else "track_id" for err in exc.errors())
        if invalid:
            rejected[", ".join(sorted(set(invalid)))] += 1
            continue

        if track.track_id not in tracks:
            tracks[track.track_id] = {
                **track.model_dump(exclude={"genre"}), **extras,
                "popularity": int(row.popularity), "genres": {track.genre},
            }
        else:
            record = tracks[track.track_id]
            record["genres"].add(track.genre)
            record["popularity"] = max(record["popularity"], int(row.popularity))

    for record in tracks.values():
        record["genres"] = sorted(record["genres"])
        record["track_genre"] = record["genres"][0]  # Compatibilidad con las consultas actuales.

    discarded = sum(rejected.values())
    console.print(f"Filas rechazadas: {discarded:,}")
    for fields, count in rejected.most_common():
        console.print(f"  Campos inválidos ({fields}): {count:,}")
    console.print(f"Filas agrupadas por ID: {len(df) - discarded - len(tracks):,}")
    console.print(f"Grabaciones únicas: {len(tracks):,}")
    return pd.DataFrame.from_records(list(tracks.values()))


# ─────────────────────────────────────────────
# PASO 3: CARGA EN SQLITE
# ─────────────────────────────────────────────

def load_to_sqlite(df: pd.DataFrame, db_path: Path) -> None:
    """Publica un catálogo completo en una ruta nueva, sin sustituir bases existentes."""
    console.rule("[bold blue]PASO 3 — Carga en SQLite[/bold blue]")
    if db_path.exists():
        raise FileExistsError(f"Ya existe {db_path}. Indica una ruta nueva con --db.")
    if df.empty:
        raise ValueError("No hay grabaciones válidas para importar")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=db_path.parent) as directory:
        staging = Path(directory) / "catalog.db"
        with closing(sqlite3.connect(staging)) as conn, conn:
            conn.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE tracks (
                    track_id TEXT PRIMARY KEY NOT NULL,
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    source TEXT NOT NULL,
                    spotify_id TEXT UNIQUE,
                    track_name TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    track_genre TEXT NOT NULL,
                    duration_ms INTEGER,
                    valence REAL NOT NULL,
                    energy REAL NOT NULL,
                    tempo REAL NOT NULL,
                    danceability REAL NOT NULL,
                    acousticness REAL NOT NULL,
                    instrumentalness REAL NOT NULL,
                    popularity INTEGER NOT NULL
                );
                CREATE TABLE track_genres (
                    track_id TEXT NOT NULL REFERENCES tracks(track_id),
                    track_genre TEXT NOT NULL,
                    PRIMARY KEY (track_id, track_genre)
                ) WITHOUT ROWID;
            """)
            df.drop(columns="genres").to_sql("tracks", conn, if_exists="append", index=False)
            conn.executemany(
                "INSERT INTO track_genres (track_id, track_genre) VALUES (?, ?)",
                ((key, genre) for key, genres in zip(df.track_id, df.genres) for genre in genres),
            )
            conn.executescript("""
                CREATE INDEX idx_valence ON tracks(valence);
                CREATE INDEX idx_energy ON tracks(energy);
                CREATE INDEX idx_tempo ON tracks(tempo);
                CREATE INDEX idx_genre ON tracks(track_genre);
                CREATE INDEX idx_acousticness ON tracks(acousticness);
                CREATE INDEX idx_danceability ON tracks(danceability);
                CREATE INDEX idx_val_energy ON tracks(valence, energy);
                CREATE INDEX idx_track_genres_genre ON track_genres(track_genre);
            """)
        # El enlace falla si otra importación creó el destino en el intervalo.
        db_path.hardlink_to(staging)

    # Tamaño del archivo generado
    db_size_mb = db_path.stat().st_size / (1024 * 1024)
    console.print(f"\n[green]✓[/green] DB creada: {db_path}")
    console.print(f"[green]✓[/green] Tamaño: {db_size_mb:.1f} MB\n")


# ─────────────────────────────────────────────
# PASO 4: VERIFICACIÓN
# ─────────────────────────────────────────────

def verify_db(db_path: Path) -> bool:
    """
    Verifica que la DB esté correctamente construida.
    Ejecuta queries de prueba que simulan lo que hará el agente.
    """
    console.rule("[bold blue]PASO 4 — Verificación[/bold blue]")

    if not db_path.exists():
        console.print(f"[red]❌ DB no encontrada: {db_path}[/red]")
        return False

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 1. Conteo total
    cursor.execute("SELECT COUNT(*) FROM tracks")
    total = cursor.fetchone()[0]
    console.print(f"[green]✓[/green] Total de tracks: {total:,}")

    # 2. Verificar columnas
    cursor.execute("PRAGMA table_info(tracks)")
    columns = [row[1] for row in cursor.fetchall()]
    console.print(f"[green]✓[/green] Columnas: {columns}")

    # 3. Distribución de audio features
    cursor.execute("""
        SELECT
            ROUND(AVG(valence), 3)     as avg_valence,
            ROUND(AVG(energy), 3)      as avg_energy,
            ROUND(AVG(tempo), 1)       as avg_tempo,
            ROUND(AVG(danceability), 3) as avg_dance,
            ROUND(AVG(acousticness), 3) as avg_acoustic
        FROM tracks
    """)
    row = cursor.fetchone()
    table = Table(title="Estadísticas del dataset")
    table.add_column("Métrica", style="cyan")
    table.add_column("Promedio", style="green")
    metrics = ["valence", "energy", "tempo", "danceability", "acousticness"]
    for metric, val in zip(metrics, row):
        table.add_row(metric, str(val))
    console.print(table)

    # 4. Queries de prueba que simulan al agente
    console.print("\n[bold]Queries de prueba (simulando al agente):[/bold]")

    test_queries = [
        ("Melancolía (V:0-0.3, E:0-0.4)",
         "SELECT COUNT(*) FROM tracks WHERE valence BETWEEN 0.0 AND 0.3 AND energy BETWEEN 0.0 AND 0.4"),
        ("Intensidad (V:0-0.4, E:0.8-1.0)",
         "SELECT COUNT(*) FROM tracks WHERE valence BETWEEN 0.0 AND 0.4 AND energy BETWEEN 0.8 AND 1.0"),
        ("Euforia (V:0.7-1.0, E:0.7-1.0)",
         "SELECT COUNT(*) FROM tracks WHERE valence BETWEEN 0.7 AND 1.0 AND energy BETWEEN 0.7 AND 1.0"),
        ("Paz (V:0.5-1.0, E:0-0.3)",
         "SELECT COUNT(*) FROM tracks WHERE valence BETWEEN 0.5 AND 1.0 AND energy BETWEEN 0.0 AND 0.3"),
    ]

    all_ok = True
    for label, sql in test_queries:
        cursor.execute(sql)
        count = cursor.fetchone()[0]
        status = "[green]✓[/green]" if count > 10 else "[red]⚠️[/red]"
        console.print(f"  {status} {label}: {count:,} canciones disponibles")
        if count < 10:
            all_ok = False

    # 5. Géneros disponibles
    has_genres = cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='track_genres'"
    ).fetchone()
    genre_table = "track_genres" if has_genres else "tracks"
    cursor.execute(f"""
        SELECT track_genre, COUNT(*) as cnt FROM {genre_table}
        GROUP BY track_genre ORDER BY cnt DESC LIMIT 10
    """)
    genres = cursor.fetchall()
    console.print("\n[green]✓[/green] Top 10 géneros:")
    for genre, count in genres:
        console.print(f"  [dim]{genre}: {count:,}[/dim]")

    conn.close()

    if all_ok:
        console.print("\n[bold green]✅ Base de datos lista para el agente.[/bold green]")
        console.print(f"   Path: [cyan]{db_path}[/cyan]\n")
    else:
        console.print("\n[yellow]⚠️  Algunas queries retornan pocos resultados. "
                      "El agente podría tener dificultades en ciertas emociones.[/yellow]\n")

    return all_ok


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Carga el dataset de Kaggle en SQLite para narrative-playlist-agent"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"Path al CSV de Kaggle (default: {DEFAULT_CSV_PATH})"
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Ruta nueva para importar o base existente para verificar (default: {DEFAULT_DB_PATH})"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Solo verifica una DB existente, no procesa el CSV"
    )
    args = parser.parse_args()

    console.print("\n[bold cyan]narrative-playlist-agent[/bold cyan] — Data Ingestion\n")

    if args.verify_only:
        verify_db(args.db)
        return

    # Pipeline completo
    df = load_csv(args.csv)
    df = clean_dataframe(df)
    try:
        load_to_sqlite(df, args.db)
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    verify_db(args.db)


if __name__ == "__main__":
    main()
