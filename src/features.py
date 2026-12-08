"""Preprocesamiento de Give Me Some Credit para entrenamiento y predicción."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted


TARGET = "SeriousDlqin2yrs"
ID = "Id"
UTILIZATION = "RevolvingUtilizationOfUnsecuredLines"
DEBT = "DebtRatio"
INCOME = "MonthlyIncome"
DEPENDENTS = "NumberOfDependents"
LATE_30 = "NumberOfTime30-59DaysPastDueNotWorse"
LATE_60 = "NumberOfTime60-89DaysPastDueNotWorse"
LATE_90 = "NumberOfTimes90DaysLate"
LATE_COLUMNS = (LATE_30, LATE_60, LATE_90)
PREDICTORS = (
    UTILIZATION,
    "age",
    LATE_30,
    DEBT,
    INCOME,
    "NumberOfOpenCreditLinesAndLoans",
    LATE_90,
    "NumberRealEstateLoansOrLines",
    LATE_60,
    DEPENDENTS,
)


def read_credit_csv(path: str | Path) -> pd.DataFrame:
    """Lee un CSV de solicitantes y normaliza el nombre del identificador."""
    frame = pd.read_csv(path).rename(columns={"Unnamed: 0": ID})
    if frame[ID].isna().any() or not frame[ID].is_unique:
        raise ValueError(f"Identificadores vacíos o repetidos en {path}")
    return frame


def predictor_groups(frame: pd.DataFrame) -> pd.Series:
    """Identifica perfiles de predictores idénticos, incluido el patrón de nulos."""
    return pd.util.hash_pandas_object(frame.loc[:, list(PREDICTORS)], index=False)


def split_labeled(
    frame: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserva ~20 % de los perfiles, estratificando por presencia de mora grave."""
    target = frame[TARGET]
    if not target.isin([0, 1]).all():
        raise ValueError("La partición etiquetada requiere un objetivo binario completo")
    groups = predictor_groups(frame)
    group_target = target.groupby(groups).max()
    _, validation_groups = train_test_split(
        group_target.index, test_size=0.2, random_state=random_state, stratify=group_target
    )
    is_validation = groups.isin(validation_groups)
    return frame.loc[~is_validation].copy(), frame.loc[is_validation].copy()


class CreditFeatures(TransformerMixin, BaseEstimator):
    """Ajusta medianas y topes con X de entrenamiento. Devuelve solo predictores."""

    def __init__(self, upper_quantile: float = 0.995):
        self.upper_quantile = upper_quantile

    @staticmethod
    def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
        values = frame.loc[:, list(PREDICTORS)].astype(float)
        values = values.replace([np.inf, -np.inf], np.nan)
        values = values.where(values.ge(0))
        values["age"] = values["age"].where(values["age"].gt(0))
        # Sin ingreso observado positivo, DebtRatio no se puede interpretar como ratio.
        values[DEBT] = values[DEBT].where(values[INCOME].gt(0))
        late = values.loc[:, list(LATE_COLUMNS)]
        sentinel = late.eq(96).all(axis=1) | late.eq(98).all(axis=1)
        values.loc[sentinel, list(LATE_COLUMNS)] = np.nan
        return values

    def fit(self, X: pd.DataFrame, y=None):
        """Aprende parámetros de limpieza sin consultar y."""
        if not 0.5 <= self.upper_quantile <= 1:
            raise ValueError("upper_quantile debe estar entre 0.5 y 1")
        values = self._normalize(X)
        medians = values.median()
        if medians.isna().any():
            empty = ", ".join(medians.index[medians.isna()])
            raise ValueError(f"Sin observaciones válidas para estimar medianas: {empty}")
        self.medians_ = medians
        self.upper_bounds_ = values[[DEBT, UTILIZATION]].quantile(self.upper_quantile)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica parámetros ya ajustados y calcula el historial de atrasos."""
        check_is_fitted(self, ["medians_", "upper_bounds_"])
        values = self._normalize(X)
        flags = pd.DataFrame(
            {
                "age_missing": values["age"].isna(),
                "income_missing": values[INCOME].isna(),
                "dependents_missing": values[DEPENDENTS].isna(),
                "debt_ratio_missing": values[DEBT].isna(),
                "utilization_missing": values[UTILIZATION].isna(),
                "utilization_over_limit": values[UTILIZATION].gt(1),
                "delinquency_history_missing": values[list(LATE_COLUMNS)].isna().any(axis=1),
            },
            index=X.index,
        ).astype("int8")
        values = values.fillna(self.medians_)
        for column, upper in self.upper_bounds_.items():
            values[column] = values[column].clip(upper=upper)

        total = values[list(LATE_COLUMNS)].sum(axis=1)
        values["delinquency_count"] = total
        values["any_delinquency"] = total.gt(0).astype("int8")
        values["delinquency_90_plus_share"] = values[LATE_90].div(total.where(total.gt(0))).fillna(0)
        return pd.concat([values, flags], axis=1)
