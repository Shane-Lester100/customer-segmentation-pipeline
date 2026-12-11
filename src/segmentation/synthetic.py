"""Synthetic stand-in for the population and customer files.

Four planted segments drive eight latent traits, and every column is a noisy function
of those traits. The data is then damaged the way survey data tends to be:

* scattered "unknown" codes in most columns,
* six mostly-empty columns,
* a block of rows answered at random (mostly middle-of-the-scale) with many gaps,
* rows whose whole neighbourhood block is blank, as if the address couldn't be matched.

Customers come from the same segments with a skewed mix, so one segment is clearly
over-represented among them. Everything is deterministic from the seed.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .spec import FeatureSpec

SEGMENTS = ("established_savers", "young_urban", "affluent_event_seekers", "family_mainstream")
POPULATION_MIX = (0.30, 0.28, 0.14, 0.28)
CUSTOMER_MIX = (0.20, 0.10, 0.48, 0.22)

TRAITS = ("age", "wealth", "urban", "event", "tradition", "family", "dreamy", "returns")
SEGMENT_PROFILES = np.array(
    [
        # age  wealth  urban  event  trad  family dreamy returns
        [1.2, 0.0, -0.8, -0.9, 1.3, -0.2, 0.3, 0.0],  # established_savers
        [-1.3, -0.9, 1.2, 0.5, -0.9, -1.0, 0.8, 0.9],  # young_urban
        [0.2, 1.4, 0.2, 1.3, -0.3, -0.2, -1.1, -1.2],  # affluent_event_seekers
        [0.0, 0.1, -0.3, -0.2, 0.4, 1.3, 0.2, 0.3],  # family_mainstream
    ]
)
TRAIT_NOISE = 0.75

# Planted share of "unknown" in each mostly-empty column.
SPARSE_COLUMNS = {
    "title_flag": 0.996,
    "senior_typology": 0.76,
    "purchase_cycle_type": 0.65,
    "micro_building_mix": 0.53,
    "birth_year": 0.44,
    "household_head_birth_band": 0.35,
}
AREA_GROUPS = ("micro_area", "postcode", "region", "postcode_area")
SURVEY_GROUP = "person"
SURVEY_GAP_RATE = (0.001, 0.01)  # scattered unknowns per survey column
OTHER_GAP_RATE = (0.01, 0.04)  # scattered unknowns per household, building or area column


@dataclass(frozen=True)
class Damage:
    noisy_share: float  # rows answered at random, with many gaps
    area_share: float  # rows whose neighbourhood block is blank
    noisy_survey_gaps: tuple[float, float] = (0.05, 0.15)
    noisy_other_gaps: tuple[float, float] = (0.40, 0.60)


POPULATION_DAMAGE = Damage(noisy_share=0.12, area_share=0.04)
CUSTOMER_DAMAGE = Damage(noisy_share=0.15, area_share=0.05)


@dataclass(frozen=True)
class SyntheticData:
    population: pd.DataFrame
    customers: pd.DataFrame
    population_segments: np.ndarray
    customer_segments: np.ndarray


# --------------------------------------------------------------------------- helpers
def _clip(values: np.ndarray, low: int, high: int) -> np.ndarray:
    return np.clip(np.rint(values), low, high)


def _schema_rng(name: str) -> np.random.Generator:
    """Fixed per-column randomness, so the schema itself never depends on the seed."""
    return np.random.default_rng(zlib.crc32(name.encode("utf-8")))


def _sample_levels(
    name: str,
    levels: Sequence,
    traits: np.ndarray,
    rng: np.random.Generator,
    strength: float,
    base: Sequence[float] | None,
) -> np.ndarray:
    loadings = _schema_rng(name).normal(0.0, strength, size=(len(levels), traits.shape[1]))
    logits = traits @ loadings.T
    if base is not None:
        logits = logits + np.log(np.asarray(base, dtype=float))
    pick = np.argmax(logits + rng.gumbel(size=logits.shape), axis=1)
    return np.asarray(levels, dtype=object)[pick]


class _Latent:
    """Per-person traits plus a few anchors that several columns share."""

    def __init__(self, segments: np.ndarray, rng: np.random.Generator) -> None:
        self.n = n = len(segments)
        self.traits = SEGMENT_PROFILES[segments] + TRAIT_NOISE * rng.standard_normal((n, len(TRAITS)))
        t = self.t = dict(zip(TRAITS, self.traits.T, strict=True))

        def noise(scale: float) -> np.ndarray:
            return scale * rng.standard_normal(n)

        self.decade = _clip(3.5 - 1.2 * t["age"] + noise(0.5), 1, 6).astype(int)
        p_alternative = 1 / (1 + np.exp(1.0 + 1.4 * t["tradition"] - 0.4 * t["dreamy"]))
        self.movement = (rng.random(n) < p_alternative).astype(int)
        self.wealth_band = _clip(3 + t["wealth"] + noise(0.5), 1, 5).astype(int)
        self.life_stage = _clip(3 + t["age"] + 0.4 * t["family"] + noise(0.6), 1, 5).astype(int)
        self.area_class = _clip(5 - 1.6 * t["wealth"] + 0.6 * t["urban"] + noise(0.8), 1, 9).astype(int)
        self.life_phase = _clip(20 + 8 * t["age"] + 4 * t["family"] + 3 * t["wealth"] + noise(4), 1, 40)
        self.family_type = _sample_levels("family_type", range(1, 6), self.traits, rng, 0.9, None).astype(float)

    def score(self, weights: Mapping[str, float]) -> np.ndarray:
        return sum(w * self.t[name] for name, w in weights.items())


# --------------------------------------------------------------------------- column rules
class Rule:
    text = False
    levels: Sequence | None = None

    def draw(self, name: str, z: _Latent, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def random_answer(self, rng: np.random.Generator, m: int) -> np.ndarray | None:
        """What a careless respondent would put; None keeps the generated value."""
        if self.levels is None:
            return None
        return np.asarray(self.levels, dtype=object if self.text else float)[
            rng.integers(0, len(self.levels), m)
        ]


@dataclass(frozen=True)
class Ordinal(Rule):
    low: int
    high: int
    weights: Mapping[str, float]
    noise: float = 0.7

    def draw(self, name: str, z: _Latent, rng: np.random.Generator) -> np.ndarray:
        mid, spread = (self.low + self.high) / 2, (self.high - self.low) / 4
        latent = z.score(self.weights) + self.noise * rng.standard_normal(z.n)
        return _clip(mid + spread * latent, self.low, self.high)

    def random_answer(self, rng: np.random.Generator, m: int) -> np.ndarray:
        middle = (self.low + self.high) // 2
        uniform = rng.integers(self.low, self.high + 1, m)
        return np.where(rng.random(m) < 0.55, middle, uniform).astype(float)


@dataclass(frozen=True)
class Categorical(Rule):
    levels: tuple
    strength: float = 0.7
    base: tuple[float, ...] | None = None
    text: bool = False

    def draw(self, name: str, z: _Latent, rng: np.random.Generator) -> np.ndarray:
        values = _sample_levels(name, self.levels, z.traits, rng, self.strength, self.base)
        return values if self.text else values.astype(float)


@dataclass(frozen=True)
class Derived(Rule):
    make: Callable[[_Latent, np.random.Generator], np.ndarray]
    levels: tuple | None = None
    text: bool = False

    def draw(self, name: str, z: _Latent, rng: np.random.Generator) -> np.ndarray:
        values = self.make(z, rng)
        return np.asarray(values, dtype=object) if self.text else np.asarray(values, dtype=float)


def _family_detail(z: _Latent, rng: np.random.Generator) -> np.ndarray:
    options = {1: (1,), 2: (2,), 3: (3, 4, 5), 4: (6, 7, 8), 5: (9, 10, 11)}
    return np.array([options[int(v)][rng.integers(len(options[int(v)]))] for v in z.family_type])


def _area_fine(z: _Latent, rng: np.random.Generator) -> np.ndarray:
    letter = _clip(2 + 1.2 * z.t["family"] + rng.standard_normal(z.n), 0, 4).astype(int)
    letter = np.where(z.area_class == 9, np.minimum(letter, 3), letter)  # 8 x 5 + 4 = 44 levels
    return np.array([f"{a}{'ABCDE'[b]}" for a, b in zip(z.area_class, letter, strict=True)], dtype=object)


def _decade_movement(codes: Mapping[int, tuple[int, int]]) -> Callable:
    inverse: dict[tuple[int, int], list[int]] = {}
    for code, pair in sorted(codes.items()):
        inverse.setdefault(tuple(pair), []).append(code)
    for decade in range(1, 7):
        for movement in (0, 1):
            if (decade, movement) not in inverse:
                raise ValueError(f"decade/movement lookup has no code for {(decade, movement)}")

    def make(z: _Latent, rng: np.random.Generator) -> np.ndarray:
        out = np.empty(z.n)
        for pair, options in inverse.items():
            rows = (z.decade == pair[0]) & (z.movement == pair[1])
            out[rows] = np.asarray(options)[rng.integers(0, len(options), rows.sum())]
        return out

    return make


def build_rules(config: PipelineConfig) -> dict[str, Rule]:
    """One generation rule per column of the bundled spec."""
    trait = {
        "trait_social": {"family": 0.5, "event": 0.3, "dreamy": 0.3},
        "trait_family": {"family": 0.9},
        "trait_religious": {"tradition": 0.9, "age": 0.3},
        "trait_material": {"wealth": 0.4, "event": 0.4},
        "trait_dreamy": {"dreamy": 1.0},
        "trait_sensual": {"event": 0.8, "tradition": -0.3},
        "trait_event": {"event": 1.0},
        "trait_cultural": {"tradition": 0.4, "age": 0.4, "dreamy": 0.2},
        "trait_rational": {"dreamy": -0.8, "wealth": 0.3},
        "trait_critical": {"dreamy": -0.4, "event": 0.3},
        "trait_dominant": {"event": 0.5, "wealth": 0.3, "family": -0.2},
        "trait_combative": {"event": 0.6, "tradition": -0.3},
        "trait_dutiful": {"tradition": 0.8, "age": 0.3},
        "trait_traditional": {"tradition": 0.9, "age": 0.4},
    }
    rules: dict[str, Rule] = {
        "age_band": Ordinal(1, 4, {"age": 1.0}, noise=0.5),
        "gender": Categorical((1, 2), 0.2, (0.48, 0.52)),
        "title_flag": Categorical((1, 2, 3, 4, 5), 0.3),
        "senior_typology": Categorical((1, 2, 3), 0.8),
        "birth_year": Derived(
            lambda z, rng: _clip(1972 - 14 * z.t["age"] + 5 * rng.standard_normal(z.n), 1925, 2002)
        ),
        "fin_minimalist": Ordinal(1, 5, {"wealth": -0.8, "tradition": 0.3}),
        "fin_saver": Ordinal(1, 5, {"tradition": 0.7, "age": 0.4, "event": -0.3}),
        "fin_preparer": Ordinal(1, 5, {"age": -0.6, "family": 0.4}),
        "fin_investor": Ordinal(1, 5, {"wealth": 0.9, "event": 0.2}),
        "fin_inconspicuous": Ordinal(1, 5, {"tradition": 0.6, "event": -0.5}),
        "fin_homeowner": Ordinal(1, 5, {"family": 0.5, "urban": -0.6, "wealth": 0.3}),
        "finance_type": Categorical(tuple(range(1, 7)), 0.8),
        "travel_style": Categorical(tuple(range(1, 13)), 0.6),
        "health_type": Ordinal(1, 3, {"age": -0.5, "wealth": 0.3}),
        "life_phase_detailed": Derived(lambda z, rng: z.life_phase),
        "life_phase": Derived(lambda z, rng: np.ceil(z.life_phase * 12 / 40)),
        "family_type_detailed": Derived(_family_detail, levels=tuple(range(1, 12))),
        "family_type": Derived(lambda z, rng: z.family_type, levels=tuple(range(1, 6))),
        "status_detailed": Derived(
            lambda z, rng: _clip(5.5 + 2.2 * z.t["wealth"] + rng.standard_normal(z.n), 1, 10),
            levels=tuple(range(1, 11)),
        ),
        "nationality_group": Categorical((1, 2, 3), 0.3, (0.86, 0.09, 0.05)),
        "decade_movement": Derived(
            _decade_movement(config.decade_movement.codes),
            levels=tuple(sorted(config.decade_movement.codes)),
        ),
        "eco_minded": Derived(
            lambda z, rng: np.where(rng.random(z.n) < 0.92, z.movement, 1 - z.movement), levels=(0, 1)
        ),
        "shopper_type": Categorical((0, 1, 2, 3), 0.7),
        **{name: Ordinal(1, 7, weights) for name, weights in trait.items()},
        "return_band": Ordinal(1, 5, {"returns": -1.0}),
        "insurance_type": Categorical((1, 2), 0.4, (0.45, 0.55)),
        "energy_profile": Categorical(tuple(range(1, 9)), 0.7),
        "household_head_birth_band": Derived(
            lambda z, rng: _clip(11 - 4 * z.t["age"] + 2 * rng.standard_normal(z.n), 1, 21)
        ),
        "household_size": Derived(
            lambda z, rng: np.minimum(1 + rng.poisson(np.exp(0.25 + 0.55 * z.t["family"])), 10)
        ),
        "household_income": Ordinal(1, 6, {"wealth": 1.0}),
        "purchase_cycle_type": Categorical(tuple(range(1, 7)), 0.5),
        "child_likelihood": Ordinal(1, 6, {"family": 0.9, "age": -0.4}),
        "residence_years": Ordinal(1, 9, {"age": 0.7, "urban": -0.4}),
        "building_households": Derived(lambda z, rng: 1 + rng.poisson(np.exp(1.2 + 0.9 * z.t["urban"]))),
        "distance_to_amenities": Ordinal(1, 7, {"urban": -0.8}),
        "building_type": Categorical(
            (1, 2, 3, 4, 5, 6, 8), 0.6, (0.55, 0.05, 0.25, 0.03, 0.02, 0.04, 0.06)
        ),
        "home_office_flag": Categorical((0, 1), 0.3, (0.99, 0.01)),
        "region_flag": Categorical(("E", "W"), 0.3, (0.21, 0.79), text=True),
        "residential_quality": Derived(
            lambda z, rng: _clip(4.5 + 1.2 * z.t["wealth"] - 0.8 * z.t["urban"] + rng.standard_normal(z.n), 1, 8)
        ),
        "area_code_fine": Derived(_area_fine, text=True),
        "area_code_coarse": Derived(lambda z, rng: z.area_class.astype(str).astype(object), text=True),
        "wealth_life_stage": Derived(
            lambda z, rng: np.char.add(z.wealth_band.astype(str), z.life_stage.astype(str)).astype(object),
            text=True,
        ),
        "micro_share_small_homes": Ordinal(0, 4, {"urban": -0.8}),
        "micro_share_mid_homes": Ordinal(0, 4, {"urban": 0.3}),
        "micro_share_large_homes": Ordinal(0, 4, {"urban": 0.8}),
        "micro_building_mix": Derived(
            lambda z, rng: _clip(2.5 + z.t["urban"] + 0.6 * rng.standard_normal(z.n), 1, 5)
        ),
        "micro_building_count": Ordinal(1, 5, {"urban": -0.5}),
        "city_distance": Ordinal(1, 7, {"urban": -0.9}),
        "population_density": Ordinal(1, 6, {"urban": 0.9}),
        "center_distance": Ordinal(1, 8, {"urban": -0.7}),
        "purchasing_power": Ordinal(1, 4, {"wealth": 0.6, "urban": 0.2}),
        "mobility": Ordinal(1, 6, {"urban": 0.6, "age": -0.5}),
        "online_affinity": Ordinal(0, 5, {"age": -0.9, "urban": 0.3}),
        "region_type": Ordinal(1, 7, {"wealth": 0.5, "urban": -0.3}),
        "area_cars": Derived(
            lambda z, rng: np.rint(
                np.exp(6.4 + 0.25 * z.t["wealth"] - 0.3 * z.t["urban"] + 0.3 * rng.standard_normal(z.n))
            )
        ),
        "area_share_small_homes": Ordinal(0, 4, {"urban": -0.7}),
        "area_share_large_homes": Ordinal(0, 4, {"urban": 0.7}),
        "area_building_mix": Derived(
            lambda z, rng: _clip(2.5 + z.t["urban"] + 0.6 * rng.standard_normal(z.n), 1, 5)
        ),
        "area_households": Ordinal(1, 5, {"urban": 0.6}),
        "area_buildings": Ordinal(1, 5, {"urban": -0.4}),
        "unemployment_level": Ordinal(1, 5, {"wealth": -0.6, "urban": 0.2}),
        "community_size": Ordinal(1, 9, {"urban": 0.9}),
    }
    return rules


# --------------------------------------------------------------------------- damage
def _plantable(codes: Sequence, text: bool) -> list:
    """Codes that can be written into a column of this kind."""
    if not text:
        return [c for c in codes if not isinstance(c, str)]
    return [str(c) for c in codes] if any(isinstance(c, str) for c in codes) else []


def _blank(
    values: np.ndarray, rows: np.ndarray, codes: list, code_share: float, rng: np.random.Generator
) -> None:
    rows = np.flatnonzero(rows) if rows.dtype == bool else rows
    if len(rows) == 0:
        return
    use_code = rng.random(len(rows)) < code_share if codes else np.zeros(len(rows), dtype=bool)
    values[rows[~use_code]] = np.nan
    if use_code.any():
        values[rows[use_code]] = np.asarray(codes, dtype=values.dtype)[
            rng.integers(0, len(codes), use_code.sum())
        ]


def _make_dataset(
    n: int,
    mix: Sequence[float],
    damage: Damage,
    spec: FeatureSpec,
    rules: Mapping[str, Rule],
    seed: int,
    tag: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    def stream(*keys: int) -> np.random.Generator:
        return np.random.default_rng([seed, tag, *keys])

    segments = stream(0).choice(len(SEGMENTS), size=n, p=np.asarray(mix))
    latent = _Latent(segments, stream(1))
    features = spec.features
    columns = {
        name: rules[name].draw(name, latent, stream(2, i)) for i, name in enumerate(features)
    }
    codes = {name: _plantable(c, rules[name].text) for name, c in spec.missing_codes().items()}
    groups = dict(zip(spec.table["feature"], spec.table["group"], strict=True))

    survey = [name for name in features if groups[name] == SURVEY_GROUP]  # keep spec order
    rng = stream(3)
    noisy = np.flatnonzero(rng.random(n) < damage.noisy_share)
    unmatched = rng.random(n) < damage.area_share

    for name in survey:  # careless respondents: mostly middle-of-the-scale answers
        answers = rules[name].random_answer(rng, len(noisy))
        if answers is not None:
            columns[name][noisy] = answers

    for name in features:  # scattered unknowns
        low, high = SURVEY_GAP_RATE if name in survey else OTHER_GAP_RATE
        rate = _schema_rng(f"{name}:gaps").uniform(low, high)
        _blank(columns[name], rng.random(n) < rate, codes[name], 0.7, rng)

    for name, share in SPARSE_COLUMNS.items():  # mostly-empty columns
        code_share = 0.0 if name == "purchase_cycle_type" else 1.0
        _blank(columns[name], rng.random(n) < share, codes[name], code_share, rng)

    for name in features:  # address not matched: the whole neighbourhood block is blank
        if groups[name] in AREA_GROUPS:
            columns[name][unmatched] = np.nan

    survey_gaps = rng.uniform(*damage.noisy_survey_gaps, size=len(noisy))
    other_gaps = rng.uniform(*damage.noisy_other_gaps, size=len(noisy))
    for name in features:  # careless respondents also leave many gaps
        share = survey_gaps if name in survey else other_gaps
        _blank(columns[name], noisy[rng.random(len(noisy)) < share], codes[name], 0.5, rng)

    frame = pd.DataFrame(
        {
            name: values
            if rules[name].text
            else (values.astype("int64") if not np.isnan(values).any() else values)
            for name, values in columns.items()
        }
    )
    return frame, segments


# --------------------------------------------------------------------------- public API
def generate(
    seed: int = 42,
    n_population: int = 40_000,
    n_customers: int = 10_000,
    spec: FeatureSpec | None = None,
    config: PipelineConfig | None = None,
) -> SyntheticData:
    """Build the population and customer tables, plus the planted segment of every row."""
    spec = spec or FeatureSpec.default()
    config = config or PipelineConfig.default()
    rules = build_rules(config)
    missing = sorted(set(spec.features) - set(rules))
    if missing:
        raise ValueError(f"no generation rule for: {missing}")
    population, pop_segments = _make_dataset(
        n_population, POPULATION_MIX, POPULATION_DAMAGE, spec, rules, seed, tag=0
    )
    customers, cust_segments = _make_dataset(
        n_customers, CUSTOMER_MIX, CUSTOMER_DAMAGE, spec, rules, seed, tag=1
    )
    return SyntheticData(population, customers, pop_segments, cust_segments)


def write_dataset(data: SyntheticData, folder: str | Path) -> dict[str, Path]:
    """Write population.csv, customers.csv and planted_segments.csv to a folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "population": folder / "population.csv",
        "customers": folder / "customers.csv",
        "segments": folder / "planted_segments.csv",
    }
    data.population.to_csv(paths["population"], index=False)
    data.customers.to_csv(paths["customers"], index=False)
    truth = pd.concat(
        [
            pd.DataFrame({"dataset": "population", "row": np.arange(len(data.population_segments)),
                          "segment": np.asarray(SEGMENTS)[data.population_segments]}),
            pd.DataFrame({"dataset": "customers", "row": np.arange(len(data.customer_segments)),
                          "segment": np.asarray(SEGMENTS)[data.customer_segments]}),
        ]
    )
    truth.to_csv(paths["segments"], index=False)
    return paths
