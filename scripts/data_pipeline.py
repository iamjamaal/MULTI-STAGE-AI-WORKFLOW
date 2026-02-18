#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Production-ready housing data pipeline.
Loads raw_housing_data.csv, applies transformations from housing_pipeline_spec.json,
handles missing values, encodes categoricals, creates new features, scales numerics,
validates, and saves processed_data.csv.
"""

import os
import json
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Dict, Any

# --- Logging setup ---
logging.basicConfig(
	level=logging.INFO,
	format='%(asctime)s %(levelname)s %(message)s',
	handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# --- Utility functions ---
def load_csv(path: str) -> pd.DataFrame:
	try:
		df = pd.read_csv(path)
		logger.info(f"Loaded CSV: {path} shape={df.shape}")
		return df
	except Exception as e:
		logger.error(f"Failed to load CSV {path}: {e}")
		raise

def load_json(path: str) -> Dict[str, Any]:
	try:
		with open(path, 'r', encoding='utf-8') as f:
			data = json.load(f)
		logger.info(f"Loaded JSON: {path}")
		return data
	except Exception as e:
		logger.error(f"Failed to load JSON {path}: {e}")
		raise

def save_csv(df: pd.DataFrame, path: str):
	try:
		df.to_csv(path, index=False)
		logger.info(f"Saved processed data to {path} shape={df.shape}")
	except Exception as e:
		logger.error(f"Failed to save CSV {path}: {e}")
		raise

# --- Schema validation ---
def validate_schema(df: pd.DataFrame, schema: Dict[str, Any]):
	missing_cols = [col for col in schema if col not in df.columns]
	if missing_cols:
		logger.error(f"Missing columns in data: {missing_cols}")
		raise ValueError(f"Missing columns: {missing_cols}")
	# Check dtypes (warn only)
	for col, props in schema.items():
		expected = props['dtype']
		actual = str(df[col].dtype)
		if expected not in actual:
			logger.warning(f"Column {col}: expected dtype {expected}, got {actual}")

# --- Null handling ---
def handle_missing(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
	strategy = spec['missing_value_strategy']['per_column']
	null_indicators = spec['missing_value_strategy'].get('null_indicator_columns', [])
	for col, strat in strategy.items():
		if col not in df.columns:
			continue
		if df[col].isnull().sum() == 0:
			continue
		s = strat['strategy']
		if s == 'drop_row':
			df = df[df[col].notnull()]
			logger.info(f"Dropped rows with nulls in {col}")
		elif s == 'median':
			median = df[col].median()
			df[col] = df[col].fillna(median)
			logger.info(f"Imputed median for {col}")
		elif s == 'mode':
			mode = df[col].mode()[0]
			df[col] = df[col].fillna(mode)
			logger.info(f"Imputed mode for {col}")
		elif s == 'constant':
			fill_value = strat.get('fill_value', 0)
			df[col] = df[col].fillna(fill_value)
			logger.info(f"Imputed constant '{fill_value}' for {col}")
		else:
			logger.error(f"Unknown missing value strategy: {s} for {col}")
			raise ValueError(f"Unknown missing value strategy: {s}")
		# Add null indicator if required
		if col in null_indicators:
			df[f"{col}_was_null"] = df[col].isnull().astype(int)
	return df

# --- Outlier handling ---
def handle_outliers(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
	outlier_cfg = spec['outlier_handling']['per_column']
	for col, strat in outlier_cfg.items():
		if col not in df.columns:
			continue
		s = strat['strategy']
		if s == 'log_transform_then_clip':
			# log1p, then clip to percentiles
			log_col = f"{col}_log"
			df[log_col] = np.log1p(df[col])
			lower = np.percentile(df[log_col], strat['clip_percentile_lower'])
			upper = np.percentile(df[log_col], strat['clip_percentile_upper'])
			df[log_col] = df[log_col].clip(lower, upper)
			logger.info(f"Log-transformed and clipped {col} to {log_col}")
		elif s == 'winsorize':
			lower = np.percentile(df[col], strat['clip_percentile_lower'])
			upper = np.percentile(df[col], strat['clip_percentile_upper'])
			df[col] = df[col].clip(lower, upper)
			logger.info(f"Winsorized {col} to [{lower}, {upper}]")
		elif s == 'cap':
			lower = strat['lower_bound']
			upper = strat['upper_bound']
			df[col] = df[col].clip(lower, upper)
			logger.info(f"Capped {col} to [{lower}, {upper}]")
		else:
			logger.warning(f"Unknown outlier strategy: {s} for {col}")
	return df

# --- Encoding ---
def encode_features(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
	enc_cfg = spec['encoding']
	# Binary yes/no
	bin_map = enc_cfg['binary_yes_no']['mapping']
	for col in enc_cfg['binary_yes_no']['columns']:
		if col in df.columns:
			df[f"{col}_enc"] = df[col].map(bin_map).astype(enc_cfg['binary_yes_no']['output_dtype'])
	# Ordinal
	ord_map = enc_cfg['ordinal']['mapping']
	for col in enc_cfg['ordinal']['columns']:
		if col in df.columns:
			df[f"{col}_encoded"] = df[col].map(ord_map).astype(enc_cfg['ordinal']['output_dtype'])
	return df

# --- Feature engineering ---
def feature_engineering(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
	for feat in spec['feature_engineering']:
		name = feat['name']
		out_col = feat['output_column']
		try:
			if name == 'price_log':
				df[out_col] = np.log1p(df['price'])
			elif name == 'area_per_bedroom':
				df[out_col] = df['area'] / df['bedrooms'].clip(lower=1)
			elif name == 'area_per_bathroom':
				df[out_col] = df['area'] / df['bathrooms'].clip(lower=1)
			elif name == 'total_rooms':
				df[out_col] = df['bedrooms'] + df['bathrooms']
			elif name == 'amenity_score':
				df[out_col] = (
					df['guestroom_enc'] + df['basement_enc'] +
					df['hotwaterheating_enc'] + df['airconditioning_enc']
				)
			elif name == 'location_premium':
				df[out_col] = df['mainroad_enc'] + df['prefarea_enc']
			elif name == 'has_parking':
				df[out_col] = (df['parking'] > 0).astype(int)
			elif name == 'area_log':
				df[out_col] = np.log1p(df['area'])
			elif name == 'bedroom_bathroom_ratio':
				df[out_col] = df['bedrooms'] / df['bathrooms'].clip(lower=1)
			elif name == 'is_multistory':
				df[out_col] = (df['stories'] > 1).astype(int)
			elif name == 'area_x_furnishing':
				df[out_col] = df['area'] * df['furnishingstatus_encoded']
			elif name == 'area_x_prefarea':
				df[out_col] = df['area'] * df['prefarea_enc']
			else:
				logger.warning(f"Unknown feature engineering: {name}")
		except Exception as e:
			logger.error(f"Feature engineering failed for {name}: {e}")
			raise
	return df

# --- Scaling ---
def scale_features(df: pd.DataFrame, spec: Dict[str, Any], fit_scalers: bool = True, scalers: Dict[str, Any] = None):
	if scalers is None:
		scalers = {}
	scaling = spec['scaling']
	# StandardScaler
	std_cols = scaling['standard_scaler']['columns']
	if fit_scalers:
		scalers['standard'] = StandardScaler()
		df[std_cols] = scalers['standard'].fit_transform(df[std_cols])
	else:
		df[std_cols] = scalers['standard'].transform(df[std_cols])
	# MinMaxScaler
	mm_cols = scaling['min_max_scaler']['columns']
	if fit_scalers:
		scalers['minmax'] = MinMaxScaler()
		df[mm_cols] = scalers['minmax'].fit_transform(df[mm_cols])
	else:
		df[mm_cols] = scalers['minmax'].transform(df[mm_cols])
	return df, scalers

# --- Validation ---
def validate_final(df: pd.DataFrame, spec: Dict[str, Any]):
	# Example: check for nulls, row count, value ranges
	null_frac = df.isnull().mean().max()
	if null_frac > 0.3:
		logger.warning(f"High null fraction in some column: {null_frac:.2f}")
	if df.shape[0] < 400:
		logger.warning(f"Row count below 400: {df.shape[0]}")
	if (df['price'] <= 0).any():
		logger.error("Non-positive price detected after processing!")
		raise ValueError("Invalid price values present.")

# --- Main pipeline ---
def main():
	try:
		# Paths
		csv_path = 'raw_housing_data.csv'
		spec_path = 'housing_pipeline_spec.json'
		out_path = 'processed_data.csv'

		# Load
		spec = load_json(spec_path)
		df = load_csv(csv_path)

		# 1. Schema validation
		validate_schema(df, spec['pipeline_metadata']['schema'])

		# 2. Null handling
		df = handle_missing(df, spec)

		# 3. Outlier handling
		df = handle_outliers(df, spec)

		# 4. Domain validation (basic)
		if (df['price'] <= 0).any():
			logger.error("Found non-positive price values. Dropping.")
			df = df[df['price'] > 0]

		# 5-6. Encoding
		df = encode_features(df, spec)

		# 7. Feature engineering
		df = feature_engineering(df, spec)

		# 8. Derived feature validation (area_per_bedroom >= 100)
		if 'area_per_bedroom' in df.columns:
			if (df['area_per_bedroom'] < 100).any():
				logger.warning("Some area_per_bedroom < 100. Flagging for review.")

		# 9-11. Scaling (fit on all data for this script)
		df, _ = scale_features(df, spec, fit_scalers=True)

		# 12. Final dataset-level checks
		validate_final(df, spec)

		# 13. Save
		save_csv(df, out_path)

		logger.info("Pipeline completed successfully.")
	except Exception as e:
		logger.exception(f"Pipeline failed: {e}")

if __name__ == '__main__':
	main()
