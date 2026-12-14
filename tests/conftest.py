import sqlite3
from importlib import import_module
from contextlib import closing
from pathlib import Path

import pytest

from sql_agent_rl.config import load_config
from sql_agent_rl.revisions import BASE_REVISION
from sql_agent_rl.environment.bird import Databases

from helpers import asset


@pytest.fixture(scope="session")
def dapo_trainer():
    pytest.importorskip("verl")
    from sql_agent_rl.rl.dapo_entry import load_dapo

    recipe = Path(__file__).resolve().parents[1] / "third_party/verl-recipe"
    load_dapo(recipe)
    module = import_module("dapo.dapo_ray_trainer")
    assert Path(module.__file__).resolve() == recipe / "dapo/dapo_ray_trainer.py"
    return module.RayDAPOTrainer


@pytest.fixture(scope="session")
def qwen():
    location = asset("SQL_AGENT_QWEN_TOKENIZER")
    from sql_agent_rl.environment.agent import QwenTemplate

    return QwenTemplate.load(location, BASE_REVISION,
                             local_files_only=True)


@pytest.fixture
def qwen_evaluator(qwen, school, settings):
    from sql_agent_rl.environment.tools import Environment
    from sql_agent_rl.evaluation import Evaluator

    return Evaluator(Environment(school, settings), qwen)


@pytest.fixture
def school(tmp_path):
    folder = tmp_path / "school"
    folder.mkdir()
    path = folder / "school.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE classes (id INTEGER PRIMARY KEY);
            CREATE TABLE pupils (id INTEGER PRIMARY KEY, class_id INTEGER REFERENCES classes,
                                 name TEXT, birthday DATE);
            INSERT INTO classes VALUES (1);
            INSERT INTO pupils VALUES (1, 1, 'Ada', '2000-01-01'), (2, 1, 'Bea', '2000-01-02'),
                (3, 1, 'Cia', '2000-01-03'), (4, 1, 'Dee', '2000-01-04');
        """)
    descriptions = folder / "database_description"
    descriptions.mkdir()
    (descriptions / "pupils.csv").write_text(
        "original_column_name,column_description,value_description\nname,Pupil's given name,\n")
    return Databases(tmp_path, ["school"])


@pytest.fixture
def settings():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "environment.toml")
