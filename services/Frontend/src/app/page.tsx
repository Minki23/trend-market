"use client";

import React, { useEffect, useRef, useState } from "react";

interface ModelCatalogItem {
  key: string;
  label: string;
  group: string;
  type: "regression" | "classification";
}

const MODEL_CATALOG: ModelCatalogItem[] = [
  // Gradient Boosting & Tree Regressors
  { key: "xgboost", label: "XGBoost Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },
  { key: "lightgbm", label: "LightGBM Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },
  { key: "catboost", label: "CatBoost Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },
  { key: "hist_gradient_boosting", label: "HistGradientBoosting Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },
  { key: "random_forest", label: "Random Forest Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },
  { key: "extra_trees", label: "Extra Trees Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },
  { key: "voting_regressor", label: "Voting Ensemble Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },
  { key: "mlp_regressor", label: "MLP Neural Net Regressor", group: "Gradient Boosting & Tree Regressors", type: "regression" },

  // Linear & Regularized Regressors
  { key: "ridge", label: "Ridge Regression (L2)", group: "Linear & Regularized Regressors", type: "regression" },
  { key: "lasso", label: "Lasso Regression (L1)", group: "Linear & Regularized Regressors", type: "regression" },
  { key: "elastic_net", label: "ElasticNet (L1+L2)", group: "Linear & Regularized Regressors", type: "regression" },
  { key: "linear_regression", label: "Linear Regression (OLS)", group: "Linear & Regularized Regressors", type: "regression" },
  { key: "bayesian_ridge", label: "Bayesian Ridge", group: "Linear & Regularized Regressors", type: "regression" },
  { key: "huber", label: "Huber Robust Regressor", group: "Linear & Regularized Regressors", type: "regression" },
  { key: "sgd_regressor", label: "SGD Linear Regressor", group: "Linear & Regularized Regressors", type: "regression" },

  // Heuristic Baselines
  { key: "momentum_baseline", label: "Momentum Baseline", group: "Heuristic Baselines", type: "regression" },
  { key: "mean_reversion_baseline", label: "Mean-Reversion Baseline", group: "Heuristic Baselines", type: "regression" },
  { key: "dummy", label: "Zero Baseline (0%)", group: "Heuristic Baselines", type: "regression" },

  // Native Multi-Class Classifiers (1..5)
  { key: "xgboost_clf", label: "XGBoost Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "lightgbm_clf", label: "LightGBM Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "catboost_clf", label: "CatBoost Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "hist_gradient_boosting_clf", label: "HistGradientBoosting Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "random_forest_clf", label: "Random Forest Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "extra_trees_clf", label: "Extra Trees Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "logistic_regression", label: "Logistic Regression Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "sgd_classifier", label: "SGD Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "mlp_classifier", label: "MLP Neural Net Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "voting_classifier", label: "Soft-Voting Ensemble Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
  { key: "dummy_classifier", label: "Prior Dummy Classifier", group: "Multi-Class Classifiers (1..5)", type: "classification" },
];

const MODEL_GROUPS = [
  "Gradient Boosting & Tree Regressors",
  "Linear & Regularized Regressors",
  "Heuristic Baselines",
  "Multi-Class Classifiers (1..5)",
];

interface LogEntry {
  id: number;
  ts: string;
  level: "INFO" | "SUCCESS" | "WARN" | "ERROR";
  source: string;
  message: string;
}

interface StockMeta {
  stock_id: number;
  ticker: string;
  name: string;
  rows?: number;
  is_xtb?: boolean;
  xtb_symbol?: string | null;
}

type ActivePage = "daily" | "predict" | "train" | "simulate" | "data" | "logs";

const API_BASE = "/api/backend";

export default function HomePage() {
  // Top-level Navigation Menu State (no page scrolling)
  const [activePage, setActivePage] = useState<ActivePage>("daily");

  // Global & Per-Workspace XTB Tradable Universe Filter (Default: true)
  const [xtbOnly, setXtbOnly] = useState<boolean>(true);
  const [xtbStocksCount, setXtbStocksCount] = useState<number>(3937);
  const [allDbStocksCount, setAllDbStocksCount] = useState<number>(10870);

  // Collapsible Sidebar Sections & Chart Collapse State for Clean Layout
  const [dailyShowAdvFees, setDailyShowAdvFees] = useState<boolean>(false);
  const [simShowTaxDetails, setSimShowTaxDetails] = useState<boolean>(false);
  const [simShowChart, setSimShowChart] = useState<boolean>(true);

  // Daily Routine (Steps 1 -> 4) State
  const [dailyPullPrices, setDailyPullPrices] = useState<boolean>(true);
  const [dailyPullAllStocks, setDailyPullAllStocks] = useState<boolean>(false);
  const [dailyCalcIndicators, setDailyCalcIndicators] = useState<boolean>(true);
  const [dailyBudget, setDailyBudget] = useState<string>("10000");
  const [dailyTopK, setDailyTopK] = useState<string>("5");
  const [dailyMaxAllocPct, setDailyMaxAllocPct] = useState<string>("25");
  const [dailyAllocMode, setDailyAllocMode] = useState<
    "weighted" | "equal" | "inverse_volatility"
  >("weighted");
  const [dailyRankingHorizon, setDailyRankingHorizon] = useState<
    "combined_1d_2d" | "2d" | "1d"
  >("combined_1d_2d");
  const [dailyModel, setDailyModel] = useState<string>("all");
  const [dailyMinReturnPct, setDailyMinReturnPct] = useState<string>("0.5");
  const [dailyMinCategory, setDailyMinCategory] = useState<string>("3");
  const [dailyPreset, setDailyPreset] = useState<string>("gpw_standard");
  const [dailyRoundWholeShares, setDailyRoundWholeShares] =
    useState<boolean>(true);
  const [dailyFilterUnprofitable, setDailyFilterUnprofitable] =
    useState<boolean>(true);
  const [dailyResponse, setDailyResponse] = useState<any>(null);
  const [dailySubTab, setDailySubTab] = useState<
    "investments" | "all_predictions"
  >("investments");
  const [dailySearchQuery, setDailySearchQuery] = useState<string>("");

  // Predict & Compare Controls
  const [stockIdInput, setStockIdInput] = useState<string>("");
  const [tickerInput, setTickerInput] = useState<string>("");
  const [maxStocksPredict, setMaxStocksPredict] = useState<string>("");
  const [tickersList, setTickersList] = useState<string[]>([]);
  const [availableStocksMeta, setAvailableStocksMeta] = useState<StockMeta[]>([]);
  const [selectedHorizons, setSelectedHorizons] = useState<number[]>([1, 2]);
  const [selectedModel, setSelectedModel] = useState<string>("xgboost");

  // Interactive Homepage Table State (Selection, View Mode, Sorting, Filtering)
  const [tableViewMode, setTableViewMode] = useState<"tickers" | "methods">(
    "tickers"
  );
  const [activeStockId, setActiveStockId] = useState<number | null>(null);
  const [tickerSearchQuery, setTickerSearchQuery] = useState<string>("");
  const [directionFilter, setDirectionFilter] = useState<string>("ALL");
  const [categoryFilter, setCategoryFilter] = useState<string>("ALL");
  const [methodTypeFilter, setMethodTypeFilter] = useState<string>("ALL");
  const [activeMethodFilter, setActiveMethodFilter] = useState<string>("ALL");
  const [methodSearchQuery, setMethodSearchQuery] = useState<string>("");

  const [tickerSortCol, setTickerSortCol] = useState<string>(
    "mean_predicted_return"
  );
  const [tickerSortAsc, setTickerSortAsc] = useState<boolean>(false);

  const [methodSortCol, setMethodSortCol] = useState<string>("rank");
  const [methodSortAsc, setMethodSortAsc] = useState<boolean>(true);

  const [lbSortCol, setLbSortCol] = useState<string>("rank");
  const [lbSortAsc, setLbSortAsc] = useState<boolean>(true);
  const [lbHorizonFilter, setLbHorizonFilter] = useState<string>("ALL");

  // Category Thresholds & Train Dataframe Selection
  const [thresholdsInput, setThresholdsInput] = useState<string>(
    "-0.05, -0.02, 0.02, 0.05"
  );
  const [customCategoriesMap, setCustomCategoriesMap] = useState<
    Record<string, string> | undefined
  >(undefined);
  const [datasetSource, setDatasetSource] = useState<string>("database_full");
  const [availableDataframes, setAvailableDataframes] = useState<any[]>([
    {
      key: "database_full",
      label: "PostgreSQL — Whole Dataset (All Stocks)",
      type: "database",
    },
    {
      key: "database_subset",
      label: "PostgreSQL — Filtered Subset (Max Stocks / Tickers)",
      type: "database",
    },
    {
      key: "dataset.parquet",
      label: "Cached Parquet — Full Dataset (dataset.parquet)",
      type: "parquet",
    },
    {
      key: "train.parquet",
      label: "Cached Parquet — Train Split (train.parquet)",
      type: "parquet",
    },
    {
      key: "validation.parquet",
      label: "Cached Parquet — Validation Split (validation.parquet)",
      type: "parquet",
    },
    {
      key: "test.parquet",
      label: "Cached Parquet — Test Split (test.parquet)",
      type: "parquet",
    },
  ]);
  const [maxStocksTrain, setMaxStocksTrain] = useState<string>("");
  const [trainTickersFilter, setTrainTickersFilter] = useState<string>("");
  const [trainStartDate, setTrainStartDate] = useState<string>("2019-01-01");
  const [trainEndDate, setTrainEndDate] = useState<string>("2023-12-31");
  const [valStartDate, setValStartDate] = useState<string>("2024-01-01");
  const [valEndDate, setValEndDate] = useState<string>("2024-12-31");
  const [testStartDate, setTestStartDate] = useState<string>("2025-01-01");
  const [testEndDate, setTestEndDate] = useState<string>("2026-12-31");
  const [trainingYears, setTrainingYears] = useState<string>("3");
  const [useCustomDateSplits, setUseCustomDateSplits] =
    useState<boolean>(false);
  const [tuneHyperparams, setTuneHyperparams] = useState<boolean>(true);
  const [waitForTrainCompletion, setWaitForTrainCompletion] =
    useState<boolean>(false);

  // Stocks, Prices & Indicators Pipeline State
  const [singleFetchTicker, setSingleFetchTicker] = useState<string>("");
  const [continuityTicker, setContinuityTicker] = useState<string>("");
  const [priceLookupStockId, setPriceLookupStockId] = useState<string>("1");
  const [dataInspectorTitle, setDataInspectorTitle] = useState<string>(
    "Database Stocks, Prices & Indicators Inspector"
  );
  const [dataInspectorPayload, setDataInspectorPayload] = useState<any>(null);
  const [pendingDeleteAction, setPendingDeleteAction] = useState<{
    path: string;
    description: string;
    label: string;
  } | null>(null);
  const [deleteConfirmText, setDeleteConfirmText] = useState<string>("");

  // Trading & Tax Simulation Service State
  const [simTickerInput, setSimTickerInput] = useState<string>("");
  const [simStockIdInput, setSimStockIdInput] = useState<string>("");
  const [simMaxStocks, setSimMaxStocks] = useState<string>("");
  const [simModel, setSimModel] = useState<string>("all");
  const [simHorizon, setSimHorizon] = useState<number>(2);
  const [simInitialCapital, setSimInitialCapital] = useState<string>("10000");
  const [simMode, setSimMode] = useState<"portfolio" | "per_stock">("portfolio");
  const [simAllocationMode, setSimAllocationMode] = useState<
    "equal" | "weighted" | "inverse_volatility"
  >("weighted");
  const [simMaxAllocationPct, setSimMaxAllocationPct] = useState<string>("25");
  const [simRankingHorizon, setSimRankingHorizon] = useState<
    "combined_1d_2d" | "2d" | "1d"
  >("combined_1d_2d");
  const [simRoundWholeShares, setSimRoundWholeShares] = useState<boolean>(true);
  const [simFilterUnprofitable, setSimFilterUnprofitable] =
    useState<boolean>(true);
  const [simAllowShort, setSimAllowShort] = useState<boolean>(true);
  const [simTopK, setSimTopK] = useState<string>("5");
  const [simDays, setSimDays] = useState<string>("90");
  const [simMinReturnPct, setSimMinReturnPct] = useState<string>("0.0");
  const [simMinCategory, setSimMinCategory] = useState<string>("3");
  const [simStopLossPct, setSimStopLossPct] = useState<string>("");
  const [simTakeProfitPct, setSimTakeProfitPct] = useState<string>("");

  const [simPreset, setSimPreset] = useState<string>("gpw_standard");
  const [simTaxRatePct, setSimTaxRatePct] = useState<string>("19.0");
  const [simTaxMode, setSimTaxMode] = useState<
    "loss_offset" | "per_trade" | "end_of_simulation"
  >("loss_offset");
  const [simCommissionPct, setSimCommissionPct] = useState<string>("0.19");
  const [simMinCommission, setSimMinCommission] = useState<string>("3.00");
  const [simSlippagePct, setSimSlippagePct] = useState<string>("0.05");
  const [simFxFeePct, setSimFxFeePct] = useState<string>("0.00");
  const [simFixedFee, setSimFixedFee] = useState<string>("0.00");

  const [simResponse, setSimResponse] = useState<any>(null);
  const [simSubTab, setSimSubTab] = useState<
    "leaderboard" | "daily" | "tickers" | "trades"
  >("daily");
  const [simActiveMethodKey, setSimActiveMethodKey] =
    useState<string>("xgboost");
  const [simSearchQuery, setSimSearchQuery] = useState<string>("");
  const [simLbSortCol, setSimLbSortCol] =
    useState<string>("net_final_capital");
  const [simLbSortAsc, setSimLbSortAsc] = useState<boolean>(false);
  const [simTickerSortCol, setSimTickerSortCol] = useState<string>("net_pnl");
  const [simTickerSortAsc, setSimTickerSortAsc] = useState<boolean>(false);
  const [simTradeSortCol, setSimTradeSortCol] = useState<string>("trade_id");
  const [simTradeSortAsc, setSimTradeSortAsc] = useState<boolean>(false);

  // Progress Bar & Status Strip State
  const [percent, setPercent] = useState<number>(0);
  const [progressState, setProgressState] = useState<
    "idle" | "running" | "completed" | "error"
  >("idle");
  const [statusHtml, setStatusHtml] = useState<string>(
    "Ready. Select a workspace above or run the 4-Step Daily Routine."
  );
  const [elapsedSecStr, setElapsedSecStr] = useState<string>("0.0s");

  // Logs & Results Sub-views
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [autoScrollLogs, setAutoScrollLogs] = useState<boolean>(true);
  const [predictSubTab, setPredictSubTab] = useState<string>("2d");
  const [logsSubTab, setLogsSubTab] = useState<"logs" | "json">("logs");
  const [latestResponse, setLatestResponse] = useState<any>(null);

  const logStreamRef = useRef<HTMLDivElement | null>(null);
  const logIdCounter = useRef<number>(1);
  const seenServerSeqs = useRef<Set<number>>(new Set());
  const timerRef = useRef<NodeJS.Timeout | null>(null);
  const simRef = useRef<NodeJS.Timeout | null>(null);
  const pollRef = useRef<NodeJS.Timeout | null>(null);
  const opStartRef = useRef<number | null>(null);
  const currentPctRef = useRef<number>(0);

  const renderGroupedModelOptions = (allOptionLabel: string) => (
    <>
      <option value="all">{allOptionLabel}</option>
      {MODEL_GROUPS.map((grp) => (
        <optgroup key={grp} label={grp}>
          {MODEL_CATALOG.filter((m) => m.group === grp).map((m) => (
            <option key={m.key} value={m.key}>
              {m.label} ({m.key})
            </option>
          ))}
        </optgroup>
      ))}
    </>
  );

  const formatTimeNow = () => {
    const now = new Date();
    return (
      now.toTimeString().split(" ")[0] +
      "." +
      String(now.getMilliseconds()).padStart(3, "0")
    );
  };

  const addLog = (
    level: "INFO" | "SUCCESS" | "WARN" | "ERROR",
    source: string,
    message: string
  ) => {
    const id = logIdCounter.current++;
    const entry: LogEntry = {
      id,
      ts: formatTimeNow(),
      level,
      source,
      message,
    };
    setLogs((prev) => [...prev.slice(-299), entry]);
  };

  useEffect(() => {
    if (autoScrollLogs && logStreamRef.current) {
      logStreamRef.current.scrollTop = logStreamRef.current.scrollHeight;
    }
  }, [logs, autoScrollLogs, activePage, logsSubTab]);

  useEffect(() => {
    addLog(
      "INFO",
      "NextJS-UI",
      "TrendMarket AI Console initialized. XTB Tradable Universe filter is active by default."
    );
    loadTickersAutocomplete();
    pollServerProgressAndLogs(false);
    return () => {
      stopAllTimers();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const stopAllTimers = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (simRef.current) {
      clearInterval(simRef.current);
      simRef.current = null;
    }
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const updateProgress = (
    newPct: number,
    msg?: string,
    state: "idle" | "running" | "completed" | "error" = "running"
  ) => {
    const clamped = Math.max(0, Math.min(100, Math.round(newPct)));
    currentPctRef.current = clamped;
    setPercent(clamped);
    setProgressState(state);
    if (msg) {
      setStatusHtml(msg);
    }
  };

  const startOperationProgress = (
    actionTitle: string,
    _targetMethods: string | string[],
    _horizons: number[]
  ) => {
    stopAllTimers();
    opStartRef.current = performance.now();
    currentPctRef.current = 2;
    updateProgress(2, `${actionTitle} — Publishing MQTT message...`, "running");

    timerRef.current = setInterval(() => {
      if (!opStartRef.current) return;
      const elapsed = ((performance.now() - opStartRef.current) / 1000).toFixed(
        1
      );
      setElapsedSecStr(`${elapsed}s`);
    }, 100);

    // Poll real backend progress & live partial simulation snapshots every 300ms
    pollRef.current = setInterval(() => pollServerProgressAndLogs(false), 300);
  };

  const stopOperationProgress = (
    success = true,
    finalMsg = "",
    serverElapsed?: number
  ) => {
    stopAllTimers();
    if (opStartRef.current) {
      const elapsed =
        serverElapsed !== undefined && serverElapsed !== null
          ? Number(serverElapsed).toFixed(2)
          : ((performance.now() - opStartRef.current) / 1000).toFixed(2);
      setElapsedSecStr(`${elapsed}s`);
    }
    opStartRef.current = null;
    if (finalMsg) {
      updateProgress(100, finalMsg, success ? "completed" : "error");
    }
  };

  const pollServerProgressAndLogs = async (manual = false) => {
    try {
      const resp = await fetch(`${API_BASE}/models/progress`);
      if (!resp.ok) {
        if (manual) {
          addLog(
            "WARN",
            "ServerSync",
            "Endpoint /models/progress not reachable on DBAccessService container."
          );
        }
        return;
      }
      const data = await resp.json();
      if (data.logs && Array.isArray(data.logs)) {
        for (const entry of data.logs) {
          if (entry.seq && !seenServerSeqs.current.has(entry.seq)) {
            seenServerSeqs.current.add(entry.seq);
            addLog(
              entry.level || "INFO",
              entry.source || "Server",
              entry.message || ""
            );
          }
        }
      }
      if (data.progress && typeof data.progress.percent === "number") {
        const p = data.progress;
        if (p.status === "running" && opStartRef.current !== null) {
          updateProgress(p.percent, p.message || "Processing...", "running");
        }
        if (p.partial_simulation && typeof p.partial_simulation === "object") {
          setSimResponse((prev: any) => {
            if (prev && !prev.is_partial && p.status !== "running") {
              return prev;
            }
            return p.partial_simulation;
          });
        }
      }
    } catch {
      if (manual) {
        addLog("WARN", "ServerSync", "Could not sync server progress logs.");
      }
    }
  };

  const loadTickersAutocomplete = async () => {
    try {
      const cfgResp = await fetch(`${API_BASE}/models/config`);
      if (cfgResp.ok) {
        const cfgData = await cfgResp.json();
        if (
          cfgData.status === "ok" &&
          Array.isArray(cfgData.available_stocks) &&
          cfgData.available_stocks.length > 0
        ) {
          const stocks: StockMeta[] = cfgData.available_stocks;
          setAvailableStocksMeta(stocks);
          setTickersList(stocks.map((s) => s.ticker));
          if (typeof cfgData.xtb_stocks_count === "number" && cfgData.xtb_stocks_count > 0) {
            setXtbStocksCount(cfgData.xtb_stocks_count);
          } else {
            const xCnt = stocks.filter((s) => s.is_xtb !== false).length;
            if (xCnt > 0) setXtbStocksCount(xCnt);
          }
          if (typeof cfgData.all_db_stocks_count === "number" && cfgData.all_db_stocks_count > 0) {
            setAllDbStocksCount(cfgData.all_db_stocks_count);
          } else {
            setAllDbStocksCount(stocks.length);
          }
          addLog(
            "INFO",
            "ModelService",
            `Loaded ${stocks.length} valid stocks with price history (XTB Tradable=${
              cfgData.xtb_stocks_count || stocks.filter((s) => s.is_xtb !== false).length
            }).`
          );
          return;
        }
      }

      let resp = await fetch(`${API_BASE}/stocks/tickers/with-prices`);
      if (!resp.ok) {
        resp = await fetch(`${API_BASE}/stocks/tickers`);
      }
      if (!resp.ok) return;
      const tickers: string[] = await resp.json();
      setTickersList(tickers);
      addLog(
        "INFO",
        "DBAccessService",
        `Loaded ${tickers.length} stock tickers from PostgreSQL.`
      );
    } catch {
      // ignore on boot
    }
  };

  // Filtered autocomplete stocks respecting the xtbOnly toggle
  const activeUniverseStocks = availableStocksMeta.filter((s) =>
    xtbOnly ? s.is_xtb !== false : true
  );
  const activeAutocompleteTickers =
    activeUniverseStocks.length > 0
      ? activeUniverseStocks.map((s) => s.ticker)
      : tickersList;

  // Lookup map from ticker -> StockMeta for XTB badges
  const stockMetaByTicker = (() => {
    const m = new Map<string, StockMeta>();
    for (const s of availableStocksMeta) {
      m.set(s.ticker.toUpperCase(), s);
    }
    return m;
  })();

  const renderXtbToggleBox = (compact = false) => (
    <div className={`xtb-filter-box ${xtbOnly ? "" : "inactive"}`}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "0.5rem",
        }}
      >
        <label
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: "0.4rem",
            margin: 0,
            cursor: "pointer",
            color: xtbOnly ? "#4ade80" : "var(--text-primary)",
            fontSize: "0.75rem",
            textTransform: "none",
          }}
        >
          <input
            type="checkbox"
            checked={xtbOnly}
            onChange={(e) => setXtbOnly(e.target.checked)}
            style={{ accentColor: "#22c55e" }}
          />
          <strong>Only XTB Tradable Stocks</strong>
          <span className="xtb-badge">XTB</span>
        </label>
        <span className="muted" style={{ fontSize: "0.7rem" }}>
          {xtbOnly
            ? `${xtbStocksCount.toLocaleString()} XTB Stocks`
            : `${allDbStocksCount.toLocaleString()} DB Stocks`}
        </span>
      </div>
      {!compact && (
        <div className="muted" style={{ fontSize: "0.69rem", lineHeight: 1.3 }}>
          {xtbOnly
            ? "Filtered to XTB cash stocks (closeOnly: false) so every recommendation & trade can be executed on XTB."
            : "Using all stocks in PostgreSQL (including non-XTB tickers)."}
        </div>
      )}
    </div>
  );

  const parseThresholds = (): number[] => {
    const raw = thresholdsInput.trim();
    if (!raw) return [-0.05, -0.02, 0.02, 0.05];
    let nums = raw
      .split(",")
      .map((s) => parseFloat(s.trim()))
      .filter((n) => !isNaN(n));
    if (nums.length === 0) return [-0.05, -0.02, 0.02, 0.05];
    if (nums.some((n) => Math.abs(n) >= 1.0)) {
      nums = nums.map((n) => n / 100.0);
    }
    nums.sort((a, b) => a - b);
    return nums;
  };

  const toggleHorizon = (h: number) => {
    setSelectedHorizons((prev) => {
      if (prev.includes(h)) {
        const next = prev.filter((x) => x !== h);
        return next.length > 0 ? next : [1, 2];
      }
      return [...prev, h].sort((a, b) => a - b);
    });
  };

  const getCategoryClass = (catId: number, totalCats: number) => {
    if (totalCats === 5) {
      return `cat-${Math.min(5, Math.max(1, catId))}`;
    }
    if (catId === 1) return "cat-1";
    if (catId === totalCats) return "cat-5";
    return "cat-other";
  };

  const buildRequestPayload = (overrideModel?: string) => {
    const modelVal = overrideModel || selectedModel;
    const thresholds = parseThresholds();
    const payload: Record<string, any> = {
      horizons: selectedHorizons,
      thresholds,
      include_metrics: true,
      model: modelVal,
      xtb_only: xtbOnly,
    };
    if (stockIdInput.trim() && !isNaN(parseInt(stockIdInput.trim(), 10))) {
      payload.stock_id = parseInt(stockIdInput.trim(), 10);
    }
    if (tickerInput.trim()) {
      payload.ticker = tickerInput.trim();
    }
    if (
      !payload.ticker &&
      !payload.stock_id &&
      maxStocksPredict.trim() &&
      parseInt(maxStocksPredict.trim(), 10) > 0
    ) {
      payload.max_stocks = parseInt(maxStocksPredict.trim(), 10);
    }
    return payload;
  };

  const handleApiResponse = (data: any) => {
    setLatestResponse(data);
    if (data.status !== "ok") {
      addLog(
        "ERROR",
        "MQTT-In",
        `Response status='${data.status}' (request_id=${data.request_id}): ${
          data.error || data.message || "Unknown error"
        }`
      );
      stopOperationProgress(
        false,
        `MQTT Status: <strong>${data.status || "error"}</strong> — ${
          data.error || data.message || "See Logs & JSON page"
        }`,
        data.elapsed_sec
      );
      return;
    }

    if (data.thresholds && Array.isArray(data.thresholds)) {
      setThresholdsInput(data.thresholds.join(", "));
    }
    if (data.categories) {
      setCustomCategoriesMap(data.categories);
    }

    if (data.stocks && data.stocks.length > 0) {
      setActiveStockId((prev) => {
        if (prev && data.stocks.some((st: any) => st.stock_id === prev)) {
          return prev;
        }
        return data.stocks[0].stock_id;
      });
      if (
        data.action === "predict" &&
        data.selected_model &&
        data.selected_model !== "all"
      ) {
        setActiveMethodFilter(String(data.selected_model));
      } else if (
        Array.isArray(data.requested_models) &&
        data.requested_models.length === 1 &&
        data.requested_models[0] !== "all"
      ) {
        setActiveMethodFilter(String(data.requested_models[0]));
      } else {
        setActiveMethodFilter("ALL");
      }
      if (data.stocks.length > 1) {
        setTableViewMode("tickers");
      } else {
        setTableViewMode("methods");
      }

      const logLimit = Math.min(data.stocks.length, 15);
      for (let i = 0; i < logLimit; i++) {
        const s = data.stocks[i];
        const tLabel = s.ticker
          ? `${s.ticker} (#${s.stock_id})`
          : `stock_id=${s.stock_id}`;
        const hKeys = Object.keys(s.horizons || {});
        for (const hk of hKeys) {
          const hInfo = s.horizons[hk];
          const c = hInfo.consensus || {};
          const best = c.best_ranked_model_pick;
          addLog(
            "SUCCESS",
            `Result-${hk}`,
            `${tLabel} (${s.datetime}) | Methods=${
              hInfo.methods_count
            } | Majority Cat=${c.majority_vote_category_label} (${(
              (c.category_agreement_ratio || 0) * 100
            ).toFixed(0)}%) | Mean Return=${
              c.mean_predicted_return_pct
            } | Best=${
              best
                ? `${best.model_name} (${best.predicted_return_pct}, Cat ${best.predicted_category})`
                : "N/A"
            }`
          );
        }
      }
      if (data.stocks.length > logLimit) {
        addLog(
          "INFO",
          "ResultSummary",
          `...and ${
            data.stocks.length - logLimit
          } more stocks predicted. Use the interactive table to sort, search, and drill down.`
        );
      }
    }

    const availHorizons: string[] = (data.horizons || [1, 2]).map(
      (h: number) => `${h}d`
    );
    if (
      !availHorizons.includes(predictSubTab) &&
      predictSubTab !== "leaderboard"
    ) {
      setPredictSubTab(
        availHorizons.includes("2d") ? "2d" : availHorizons[0] || "2d"
      );
    }

    stopOperationProgress(
      true,
      `Completed <code>${data.action}</code> (request_id=<code>${
        data.request_id
      }</code>) for ${data.stocks ? data.stocks.length : 0} stock(s) in ${
        data.elapsed_sec || 0
      }s.`,
      data.elapsed_sec
    );
  };

  const runSingleOrSelectedPrediction = async (
    overridePayload?: Record<string, any>
  ) => {
    if (selectedModel === "all" && !overridePayload?.model) {
      return runCompareAllMethods(overridePayload);
    }
    setActivePage("predict");
    const payload = overridePayload || buildRequestPayload(selectedModel);
    const universeDesc = payload.xtb_only ? "XTB stocks" : "ALL DB stocks";
    const targetLabel = payload.ticker
      ? `ticker=${payload.ticker}`
      : payload.stock_id
      ? `stock_id=${payload.stock_id}`
      : `${universeDesc}${payload.max_stocks ? ` (limit=${payload.max_stocks})` : ""}`;
    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/predict -> MQTT 'model/predict' (${targetLabel}, model='${payload.model}', xtb_only=${payload.xtb_only})`
    );
    startOperationProgress(
      `Predicting (${targetLabel}) with <strong>${payload.model}</strong>`,
      payload.model,
      payload.horizons
    );

    try {
      const resp = await fetch(`${API_BASE}/models/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      handleApiResponse(data);
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `POST /models/predict failed: ${err.message}`);
      stopOperationProgress(false, `Request failed: ${err.message}`);
    }
  };

  const runCompareAllMethods = async (
    overridePayload?: Record<string, any>
  ) => {
    setActivePage("predict");
    const payload = overridePayload
      ? { ...overridePayload, model: "all", xtb_only: overridePayload.xtb_only ?? xtbOnly }
      : buildRequestPayload("all");
    const universeDesc = payload.xtb_only ? "XTB stocks" : "ALL DB stocks";
    const targetLabel = payload.ticker
      ? `ticker=${payload.ticker}`
      : payload.stock_id
      ? `stock_id=${payload.stock_id}`
      : `${universeDesc}${payload.max_stocks ? ` (limit=${payload.max_stocks})` : ""}`;
    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/compare -> MQTT 'model/compare' (${targetLabel}, ALL 29 methods, xtb_only=${payload.xtb_only})`
    );
    startOperationProgress(
      `Comparing ALL 29 Methods (${targetLabel})`,
      "all",
      payload.horizons
    );

    try {
      const resp = await fetch(`${API_BASE}/models/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      handleApiResponse(data);
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `POST /models/compare failed: ${err.message}`);
      stopOperationProgress(false, `Comparison request failed: ${err.message}`);
    }
  };

  const saveThresholdsViaMqtt = async () => {
    const thresholds = parseThresholds();
    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/config -> MQTT 'model/config' (thresholds=${JSON.stringify(
        thresholds
      )}, persist=true)`
    );
    startOperationProgress(
      "Updating Category Thresholds via MQTT",
      "config",
      selectedHorizons
    );

    try {
      const resp = await fetch(`${API_BASE}/models/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          thresholds,
          horizons: selectedHorizons,
          persist: true,
        }),
      });
      const data = await resp.json();
      setLatestResponse((prev: any) => prev || data);
      if (data.status === "ok" && data.classification) {
        setCustomCategoriesMap(data.classification.categories);
        addLog(
          "SUCCESS",
          "MQTT-In",
          `Thresholds updated: ${JSON.stringify(
            data.classification.thresholds
          )} (${data.classification.num_categories} categories)`
        );
        stopOperationProgress(
          true,
          `Updated category thresholds via MQTT (${data.classification.num_categories} categories).`,
          data.elapsed_sec
        );
      } else {
        addLog(
          "ERROR",
          "MQTT-In",
          `Config update error: ${
            data.error || data.message || JSON.stringify(data)
          }`
        );
        stopOperationProgress(
          false,
          `MQTT response (${data.status || "info"}): ${
            data.error || data.message || "Check Logs & JSON"
          }`,
          data.elapsed_sec
        );
      }
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `Failed to update thresholds: ${err.message}`);
      stopOperationProgress(false, `Failed to update thresholds: ${err.message}`);
    }
  };

  const loadConfig = async () => {
    addLog(
      "INFO",
      "HTTP-Out",
      "GET /models/config -> Querying active ModelService configuration via MQTT..."
    );
    startOperationProgress("Loading ModelService Configuration", "config", [1, 2]);
    try {
      const resp = await fetch(`${API_BASE}/models/config`);
      const data = await resp.json();
      if (data.status === "ok" && data.classification) {
        setThresholdsInput(data.classification.thresholds.join(", "));
        setCustomCategoriesMap(data.classification.categories);
        if (Array.isArray(data.available_dataframes)) {
          setAvailableDataframes(data.available_dataframes);
        }
        if (Array.isArray(data.available_stocks) && data.available_stocks.length > 0) {
          setAvailableStocksMeta(data.available_stocks);
          setTickersList(data.available_stocks.map((s: any) => s.ticker));
        }
        if (typeof data.xtb_stocks_count === "number" && data.xtb_stocks_count > 0) {
          setXtbStocksCount(data.xtb_stocks_count);
        }
        if (typeof data.all_db_stocks_count === "number" && data.all_db_stocks_count > 0) {
          setAllDbStocksCount(data.all_db_stocks_count);
        }
        if (data.data_frame_defaults) {
          const dfd = data.data_frame_defaults;
          if (dfd.start_date) setTrainStartDate(dfd.start_date);
          if (dfd.train_end) setTrainEndDate(dfd.train_end);
          if (dfd.val_end) setValEndDate(dfd.val_end);
          if (dfd.training_years) setTrainingYears(String(dfd.training_years));
        }
        const regCount = (data.available_regression_models || []).length;
        const clfCount = (data.available_classification_models || []).length;
        addLog(
          "SUCCESS",
          "MQTT-In",
          `Loaded config (default_horizon=${data.default_horizon}d, ${regCount} reg + ${clfCount} clf models)`
        );
        stopOperationProgress(
          true,
          `Loaded configuration (default horizon=${data.default_horizon}d, ${data.classification.num_categories} categories).`,
          data.elapsed_sec
        );
      } else {
        stopOperationProgress(
          false,
          `ModelService config status: ${data.status || "unknown"}`
        );
      }
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `Could not reach /models/config: ${err.message}`);
      stopOperationProgress(false, `Could not reach /models/config: ${err.message}`);
    }
  };

  const fetchLatestResult = async () => {
    addLog(
      "INFO",
      "HTTP-Out",
      "GET /models/result/latest -> Fetching cached MQTT reply..."
    );
    try {
      const resp = await fetch(`${API_BASE}/models/result/latest`);
      const data = await resp.json();
      if (data && Object.keys(data).length > 0) {
        addLog(
          "SUCCESS",
          "Cache",
          `Loaded cached result (request_id=${data.request_id})`
        );
        handleApiResponse(data);
      } else {
        updateProgress(
          0,
          "No cached MQTT result in DBAccessService yet.",
          "completed"
        );
      }
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `Error fetching latest result: ${err.message}`);
    }
  };

  const triggerTraining = async () => {
    const thresholds = parseThresholds();
    const trainPayload: Record<string, any> = {
      dataset_source: datasetSource,
      horizons: selectedHorizons,
      thresholds,
      include_classification_models: true,
      tune: tuneHyperparams,
      reuse_parquet: datasetSource.endsWith(".parquet"),
      training_years: parseInt(trainingYears, 10) || 3,
      start_date: trainStartDate || "2019-01-01",
      xtb_only: xtbOnly,
    };

    if (datasetSource === "database_full") {
      trainPayload.max_stocks = null;
    } else if (datasetSource === "database_subset") {
      if (maxStocksTrain.trim() && parseInt(maxStocksTrain.trim(), 10) > 0) {
        trainPayload.max_stocks = parseInt(maxStocksTrain.trim(), 10);
      }
      if (trainTickersFilter.trim()) {
        const tList = trainTickersFilter
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean);
        if (tList.length > 0) {
          trainPayload.tickers = tList;
        }
      }
    }

    if (useCustomDateSplits) {
      if (trainStartDate) trainPayload.train_start = trainStartDate;
      if (trainEndDate) trainPayload.train_end = trainEndDate;
      if (valStartDate) trainPayload.val_start = valStartDate;
      if (valEndDate) trainPayload.val_end = valEndDate;
      if (testStartDate) trainPayload.test_start = testStartDate;
      if (testEndDate) {
        trainPayload.test_end = testEndDate;
        trainPayload.end_date = testEndDate;
      }
    }

    const scopeDesc =
      datasetSource === "database_full"
        ? `PostgreSQL Dataset (${xtbOnly ? "XTB Stocks Only" : "All DB Stocks"})`
        : datasetSource === "database_subset"
        ? `PostgreSQL Subset (max_stocks=${trainPayload.max_stocks || "ALL"}, xtb_only=${xtbOnly})`
        : `Parquet Dataframe (${datasetSource})`;

    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/train -> Training on [${scopeDesc}] for horizons=${JSON.stringify(
        selectedHorizons
      )}...`
    );

    startOperationProgress(
      `Training Models on <strong>${scopeDesc}</strong>`,
      "all",
      selectedHorizons
    );

    try {
      const resp = await fetch(
        `${API_BASE}/models/train?waitForCompletion=${waitForTrainCompletion}&timeoutSeconds=0`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(trainPayload),
        }
      );
      const data = await resp.json();
      setLatestResponse((prev: any) =>
        waitForTrainCompletion ? data : prev || data
      );
      if (
        waitForTrainCompletion &&
        data.status === "ok" &&
        data.results_by_horizon
      ) {
        const lbMap: Record<string, any[]> = {};
        for (const [hk, hVal] of Object.entries<any>(data.results_by_horizon)) {
          lbMap[hk] = hVal.leaderboard || [];
          addLog(
            "SUCCESS",
            `Train-${hk}`,
            `Trained ${hVal.models_evaluated} models on [${scopeDesc}] | Best: ${hVal.best_model_name}`
          );
        }
        setLatestResponse({ ...data, leaderboard: lbMap });
        stopOperationProgress(
          true,
          `Completed training on <strong>${scopeDesc}</strong> in ${data.elapsed_sec}s.`,
          data.elapsed_sec
        );
      } else {
        addLog(
          "SUCCESS",
          "MQTT-Out",
          `Training job accepted (request_id=${data.request_id}): ${
            data.message || "Running in background."
          }`
        );
        stopOperationProgress(
          true,
          `Training job dispatched on <strong>${scopeDesc}</strong> (${data.status}).`
        );
      }
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `Failed to dispatch training: ${err.message}`);
      stopOperationProgress(false, `Failed to dispatch training: ${err.message}`);
    }
  };

  const triggerIndicatorCalculation = async (
    endpoint = "/stocks/indicators/calculate"
  ) => {
    addLog(
      "INFO",
      "HTTP-Out",
      `POST ${endpoint} -> Starting indicator calculation...`
    );
    updateProgress(
      35,
      `Triggering indicator calculation (<code>POST ${endpoint}</code>)...`,
      "running"
    );
    try {
      const resp = await fetch(`${API_BASE}${endpoint}`, { method: "POST" });
      const data = await resp.json();
      setDataInspectorTitle(`POST ${endpoint}`);
      setDataInspectorPayload(data);
      addLog(
        "SUCCESS",
        "IndicatorSvc",
        `Status='${data.status}': ${data.message}`
      );
      updateProgress(
        100,
        `Indicator calculation: <strong>${data.status}</strong> — ${data.message}`,
        "completed"
      );
    } catch (err: any) {
      addLog("ERROR", "IndicatorSvc", `Indicator trigger failed: ${err.message}`);
      updateProgress(100, `Indicator trigger failed: ${err.message}`, "error");
    }
  };

  const callStockPipelineEndpoint = async (
    method: "GET" | "POST" | "DELETE",
    path: string,
    description: string
  ) => {
    addLog("INFO", "HTTP-Out", `${method} ${path} -> ${description}`);
    updateProgress(
      25,
      `${description} (<code>${method} ${path}</code>)...`,
      "running"
    );
    try {
      const resp = await fetch(`${API_BASE}${path}`, { method });
      const text = await resp.text();
      let parsed: any = text;
      try {
        parsed = text
          ? JSON.parse(text)
          : { status: "ok", httpStatus: resp.status };
      } catch {
        parsed = {
          status: resp.ok ? "ok" : "error",
          httpStatus: resp.status,
          raw: text,
        };
      }
      setDataInspectorTitle(`${method} ${path} — ${description}`);
      setDataInspectorPayload(parsed);

      const summaryInfo = Array.isArray(parsed)
        ? `${parsed.length} record(s)`
        : typeof parsed === "object" && parsed !== null
        ? `${Object.keys(parsed).length} key(s)`
        : String(parsed);

      addLog(
        resp.ok ? "SUCCESS" : "ERROR",
        "DBAccess-API",
        `${method} ${path} [${resp.status}] -> ${summaryInfo}`
      );
      updateProgress(
        100,
        `Completed <code>${method} ${path}</code> (${summaryInfo}).`,
        resp.ok ? "completed" : "error"
      );
      setActivePage("data");
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `${method} ${path} failed: ${err.message}`);
      updateProgress(100, `${method} ${path} failed: ${err.message}`, "error");
    }
  };

  // ==================== DAILY ROUTINE (STEPS 1 -> 4) FUNCTIONS ====================
  const runDailyRoutine = async (quickPredictOnly = false) => {
    setActivePage("daily");
    const skipPull = quickPredictOnly ? true : !dailyPullPrices;
    const skipInd = quickPredictOnly ? true : !dailyCalcIndicators;
    const payload: Record<string, any> = {
      skip_price_pull: skipPull,
      pull_all_stocks: dailyPullAllStocks,
      skip_indicators: skipInd,
      xtb_only: xtbOnly,
      model: dailyModel,
      horizons: [1, 2],
      ranking_horizon: dailyRankingHorizon,
      budget: parseFloat(dailyBudget) || 10000.0,
      top_k: parseInt(dailyTopK, 10) || 5,
      max_allocation_pct: parseFloat(dailyMaxAllocPct) || 25.0,
      allocation_mode: dailyAllocMode,
      min_predicted_return_pct: parseFloat(dailyMinReturnPct) || 0.0,
      min_predicted_category: parseInt(dailyMinCategory, 10) || 1,
      round_whole_shares: dailyRoundWholeShares,
      filter_unprofitable_after_fees: dailyFilterUnprofitable,
      preset: dailyPreset,
      thresholds: parseThresholds(),
    };
    if (maxStocksPredict.trim() && parseInt(maxStocksPredict.trim(), 10) > 0) {
      payload.max_stocks = parseInt(maxStocksPredict.trim(), 10);
    }

    const universeLabel = xtbOnly ? "XTB Tradable Stocks" : "All DB Stocks";
    const modeDesc = quickPredictOnly
      ? `Quick Daily Routine (Steps 3→4 on ${universeLabel})`
      : `Full Daily Routine (Steps 1→4 on ${universeLabel}: Pull=${!skipPull}, Indicators=${!skipInd})`;

    addLog(
      "INFO",
      "DailyRoutine",
      `POST /daily-routine/run -> ${modeDesc} (xtb_only=${xtbOnly}, budget=${payload.budget}, topK=${payload.top_k}, maxPerStock=${payload.max_allocation_pct}%)`
    );
    startOperationProgress(modeDesc, dailyModel, [1, 2]);

    try {
      const resp = await fetch(`${API_BASE}/daily-routine/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      setDailyResponse(data);
      setLatestResponse(data);

      if (data.status && data.status !== "ok") {
        addLog(
          "ERROR",
          "DailyRoutine",
          `Daily Routine error: ${data.error || data.message || data.status}`
        );
        stopOperationProgress(
          false,
          `Daily Routine error: ${data.error || data.message || data.status}`,
          data.total_elapsed_sec || data.elapsed_sec
        );
        return;
      }

      const plan = data.investment_plan;
      if (plan) {
        addLog(
          "SUCCESS",
          "InvestmentPlan",
          `Diversified ${plan.positions_count} stock(s) | Allocated=${plan.total_allocated_capital} (${plan.allocation_utilization_pct}%) | Cash Reserve=${plan.unallocated_cash} | Exp Net Profit=${
            plan.expected_portfolio_net_profit >= 0 ? "+" : ""
          }${plan.expected_portfolio_net_profit} (${
            plan.expected_portfolio_net_return_pct >= 0 ? "+" : ""
          }${plan.expected_portfolio_net_return_pct}%)`
        );
      }

      stopOperationProgress(
        true,
        `Completed Daily Routine in ${
          data.total_elapsed_sec || data.elapsed_sec || 0
        }s. Recommended <strong>${
          plan?.positions_count ?? 0
        }</strong> diversified investment(s) (${fmtMoney(
          plan?.total_allocated_capital ?? 0
        )} invested, ${fmtMoney(plan?.unallocated_cash ?? 0)} cash reserve).`,
        data.total_elapsed_sec || data.elapsed_sec
      );
    } catch (err: any) {
      addLog(
        "ERROR",
        "DailyRoutine",
        `Daily Routine request failed: ${err.message}`
      );
      stopOperationProgress(
        false,
        `Daily Routine request failed: ${err.message}`
      );
    }
  };

  // ==================== TRADING & TAX SIMULATION FUNCTIONS ====================
  const applyTaxPreset = (presetKey: string) => {
    setSimPreset(presetKey);
    if (presetKey === "gpw_standard") {
      setSimTaxRatePct("19.0");
      setSimTaxMode("loss_offset");
      setSimCommissionPct("0.19");
      setSimMinCommission("3.00");
      setSimSlippagePct("0.05");
      setSimFxFeePct("0.00");
      setSimFixedFee("0.00");
    } else if (presetKey === "zero_commission") {
      setSimTaxRatePct("19.0");
      setSimTaxMode("loss_offset");
      setSimCommissionPct("0.00");
      setSimMinCommission("0.00");
      setSimSlippagePct("0.10");
      setSimFxFeePct("0.00");
      setSimFixedFee("0.00");
    } else if (presetKey === "ike_ikze_tax_free") {
      setSimTaxRatePct("0.0");
      setSimTaxMode("loss_offset");
      setSimCommissionPct("0.19");
      setSimMinCommission("3.00");
      setSimSlippagePct("0.05");
      setSimFxFeePct("0.00");
      setSimFixedFee("0.00");
    } else if (presetKey === "foreign_fx_broker") {
      setSimTaxRatePct("19.0");
      setSimTaxMode("loss_offset");
      setSimCommissionPct("0.15");
      setSimMinCommission("1.00");
      setSimSlippagePct("0.05");
      setSimFxFeePct("0.50");
      setSimFixedFee("0.00");
    } else if (presetKey === "zero_friction") {
      setSimTaxRatePct("0.0");
      setSimTaxMode("loss_offset");
      setSimCommissionPct("0.00");
      setSimMinCommission("0.00");
      setSimSlippagePct("0.00");
      setSimFxFeePct("0.00");
      setSimFixedFee("0.00");
    }
  };

  const buildSimulationPayload = (overrideModel?: string) => {
    const modelVal = overrideModel || simModel;
    const payload: Record<string, any> = {
      model: modelVal,
      horizon: simHorizon,
      xtb_only: xtbOnly,
      initial_capital: parseFloat(simInitialCapital) || 10000.0,
      simulation_mode: simMode,
      allocation_mode: simAllocationMode,
      max_allocation_pct: parseFloat(simMaxAllocationPct) || 25.0,
      ranking_horizon: simRankingHorizon,
      round_whole_shares: simRoundWholeShares,
      filter_unprofitable_after_fees: simFilterUnprofitable,
      allow_short: simAllowShort,
      top_k: parseInt(simTopK, 10) || 5,
      simulation_days: parseInt(simDays, 10) || 90,
      min_predicted_return_pct: parseFloat(simMinReturnPct) || 0.0,
      min_predicted_category: parseInt(simMinCategory, 10) || 1,
      preset: simPreset,
      tax_rate_pct: parseFloat(simTaxRatePct) || 0.0,
      tax_mode: simTaxMode,
      commission_pct: parseFloat(simCommissionPct) || 0.0,
      min_commission: parseFloat(simMinCommission) || 0.0,
      slippage_pct: parseFloat(simSlippagePct) || 0.0,
      fx_fee_pct: parseFloat(simFxFeePct) || 0.0,
      fixed_fee_per_trade: parseFloat(simFixedFee) || 0.0,
      thresholds: parseThresholds(),
    };

    if (simStockIdInput.trim() && !isNaN(parseInt(simStockIdInput.trim(), 10))) {
      payload.stock_id = parseInt(simStockIdInput.trim(), 10);
    }
    if (simTickerInput.trim()) {
      payload.ticker = simTickerInput.trim();
    }
    if (
      !payload.ticker &&
      !payload.stock_id &&
      simMaxStocks.trim() &&
      parseInt(simMaxStocks.trim(), 10) > 0
    ) {
      payload.max_stocks = parseInt(simMaxStocks.trim(), 10);
    }
    if (simStopLossPct.trim() && parseFloat(simStopLossPct) > 0) {
      payload.stop_loss_pct = parseFloat(simStopLossPct);
    }
    if (simTakeProfitPct.trim() && parseFloat(simTakeProfitPct) > 0) {
      payload.take_profit_pct = parseFloat(simTakeProfitPct);
    }
    return payload;
  };

  const runTradingSimulation = async (forceAll = false) => {
    setActivePage("simulate");
    const chosenModel = forceAll ? "all" : simModel;
    const endpoint =
      chosenModel === "all" ? "/simulations/compare" : "/simulations/run";
    const payload = buildSimulationPayload(chosenModel);
    const universeDesc = payload.xtb_only ? "XTB stocks" : "ALL DB stocks";
    const targetDesc = payload.ticker
      ? `ticker=${payload.ticker}`
      : payload.stock_id
      ? `stock_id=${payload.stock_id}`
      : `${universeDesc}${payload.max_stocks ? ` (limit=${payload.max_stocks})` : ""}`;

    addLog(
      "INFO",
      "Simulation-Out",
      `POST ${endpoint} -> MQTT '${
        chosenModel === "all" ? "simulation/compare" : "simulation/run"
      }' (${targetDesc}, xtb_only=${payload.xtb_only}, horizon=${payload.horizon}d, tax=${payload.tax_rate_pct}%, fee=${payload.commission_pct}%)`
    );

    startOperationProgress(
      `Simulating ${
        chosenModel === "all" ? "ALL 29 Methods + Buy & Hold" : chosenModel
      } on ${targetDesc}`,
      chosenModel,
      [payload.horizon]
    );

    try {
      const resp = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      setSimResponse(data);
      setLatestResponse(data);

      if (data.status !== "ok") {
        addLog(
          "ERROR",
          "Simulation-In",
          `Simulation error (id=${data.request_id}): ${
            data.error || data.message || "Unknown error"
          }`
        );
        stopOperationProgress(
          false,
          `Simulation error: ${data.error || data.message || "Check Logs"}`,
          data.elapsed_sec
        );
        return;
      }

      if (data.primary_model_key) {
        setSimActiveMethodKey(String(data.primary_model_key));
      } else if (Array.isArray(data.leaderboard) && data.leaderboard.length > 0) {
        setSimActiveMethodKey(String(data.leaderboard[0].model_key));
      }

      const best = data.best_method;
      if (best) {
        addLog(
          "SUCCESS",
          "SimResult",
          `Best Method: ${best.model_name} | Net Final=${best.net_final_capital} (${
            best.net_return_pct >= 0 ? "+" : ""
          }${best.net_return_pct}%) | Gross=${best.gross_final_capital} | Tax Paid=${
            best.total_tax_paid
          } | Broker Fees=${best.total_commissions_paid} | Trades=${best.total_trades}`
        );
      }

      stopOperationProgress(
        true,
        `Completed simulation (${data.stocks_evaluated || 1} stock(s), ${
          data.trading_sessions || 0
        } sessions) in ${data.elapsed_sec || 0}s. Top Net Pick: <strong>${
          best?.model_name || "—"
        }</strong> (${best?.net_return_pct >= 0 ? "+" : ""}${
          best?.net_return_pct ?? 0
        }% after taxes &amp; fees).`,
        data.elapsed_sec
      );
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `Simulation request failed: ${err.message}`);
      stopOperationProgress(false, `Simulation request failed: ${err.message}`);
    }
  };

  // Computed values
  const parsedThresholds = parseThresholds();
  const numCategories = parsedThresholds.length + 1;

  const categoryBins = Array.from({ length: numCategories }, (_, idx) => {
    const c = idx + 1;
    let label = "";
    if (customCategoriesMap && customCategoriesMap[String(c)]) {
      label = customCategoriesMap[String(c)];
    } else if (c === 1) {
      label = `1 (-inf to ${(parsedThresholds[0] * 100).toFixed(1)}%)`;
    } else if (c === numCategories) {
      label = `${c} (+${(
        parsedThresholds[parsedThresholds.length - 1] * 100
      ).toFixed(1)}% to +inf)`;
    } else {
      const lo = (parsedThresholds[c - 2] * 100).toFixed(1);
      const hi = (parsedThresholds[c - 1] * 100).toFixed(1);
      label = `${c} (${lo}% to ${hi}%)`;
    }
    return { id: c, label, cls: getCategoryClass(c, numCategories) };
  });

  const availableHorizonKeys: string[] = (latestResponse?.horizons || [2, 1])
    .map((h: number) => `${h}d`)
    .sort((a: string, b: string) => parseInt(b, 10) - parseInt(a, 10));

  const stocksList: any[] = latestResponse?.stocks || [];
  const currentStock =
    stocksList.find((st) => st.stock_id === activeStockId) || stocksList[0];
  const currentHorizonData = currentStock?.horizons?.[predictSubTab];
  const consensus = currentHorizonData?.consensus || {};
  const methodsList: any[] = currentHorizonData?.predictions_by_method || [];

  const availableMethodsInResult: Array<{
    model_key: string;
    model_name: string;
    model_type: string;
  }> = (() => {
    const map = new Map<
      string,
      { model_key: string; model_name: string; model_type: string }
    >();
    for (const st of stocksList) {
      const mArr: any[] =
        st.horizons?.[predictSubTab]?.predictions_by_method || [];
      for (const m of mArr) {
        if (m.model_key && !map.has(m.model_key)) {
          map.set(m.model_key, {
            model_key: String(m.model_key),
            model_name: String(m.model_name || m.model_key),
            model_type: String(m.model_type || "regression"),
          });
        }
      }
    }
    return Array.from(map.values());
  })();

  const selectedSingleMethodMeta =
    activeMethodFilter !== "ALL"
      ? availableMethodsInResult.find(
          (m) => m.model_key === activeMethodFilter
        ) || {
          model_key: activeMethodFilter,
          model_name: activeMethodFilter,
          model_type: "regression",
        }
      : null;

  const toggleTickerSort = (col: string) => {
    if (tickerSortCol === col) {
      setTickerSortAsc(!tickerSortAsc);
    } else {
      setTickerSortCol(col);
      setTickerSortAsc(col === "ticker" || col === "stock_id");
    }
  };

  const toggleMethodSort = (col: string) => {
    if (methodSortCol === col) {
      setMethodSortAsc(!methodSortAsc);
    } else {
      setMethodSortCol(col);
      setMethodSortAsc(
        col === "rank" || col === "model_name" || col === "val_mae"
      );
    }
  };

  const toggleLbSort = (col: string) => {
    if (lbSortCol === col) {
      setLbSortAsc(!lbSortAsc);
    } else {
      setLbSortCol(col);
      setLbSortAsc(col === "rank" || col === "model_name" || col === "val_mae");
    }
  };

  const sortArrow = (activeCol: string, col: string, asc: boolean) => {
    if (activeCol !== col) return " ⇅";
    return asc ? " ▲" : " ▼";
  };

  const tickerOverviewRows = stocksList
    .map((st) => {
      const hData = st.horizons?.[predictSubTab] || {};
      const c = hData.consensus || {};
      const predsByMethod: any[] = hData.predictions_by_method || [];
      const singleMethodPred =
        activeMethodFilter !== "ALL"
          ? predsByMethod.find((m) => m.model_key === activeMethodFilter)
          : null;
      const best =
        singleMethodPred ||
        c.best_ranked_model_pick ||
        (predsByMethod[0] ?? null);
      const tMeta = availableStocksMeta.find((m) => m.stock_id === st.stock_id);
      const tickerStr = st.ticker || tMeta?.ticker || `ID#${st.stock_id}`;
      const nameStr = st.name || tMeta?.name || tickerStr;
      const isXtb = tMeta ? tMeta.is_xtb !== false : true;
      const xtbSym = tMeta?.xtb_symbol || null;

      if (activeMethodFilter !== "ALL" && !singleMethodPred) {
        return null;
      }

      const effRet = singleMethodPred
        ? Number(singleMethodPred.predicted_return ?? 0)
        : Number(c.mean_predicted_return ?? 0);
      const effRetPct = singleMethodPred
        ? String(singleMethodPred.predicted_return_pct || "0.00%")
        : String(c.mean_predicted_return_pct || "0.00%");
      const effMedRet = singleMethodPred
        ? Number(singleMethodPred.predicted_return ?? 0)
        : Number(c.median_predicted_return ?? 0);
      const effMedRetPct = singleMethodPred
        ? String(singleMethodPred.predicted_return_pct || "0.00%")
        : String(c.median_predicted_return_pct || "0.00%");
      const effDir = singleMethodPred
        ? String(singleMethodPred.predicted_direction || "UP")
        : String(c.majority_direction || "UP");
      const effDirAgree = singleMethodPred
        ? 1.0
        : Number(c.direction_agreement_ratio ?? 0);
      const effCat = singleMethodPred
        ? Number(singleMethodPred.predicted_category ?? 3)
        : Number(c.majority_vote_category ?? 3);
      const effCatLabel = singleMethodPred
        ? String(
            singleMethodPred.category_label ||
              `Cat ${singleMethodPred.predicted_category ?? 3}`
          )
        : String(
            c.majority_vote_category_label ||
              `Cat ${c.majority_vote_category ?? 3}`
          );
      const effCatAgree = singleMethodPred
        ? 1.0
        : Number(c.category_agreement_ratio ?? 0);

      const closeNum =
        st.close !== null && st.close !== undefined ? Number(st.close) : null;
      const predPrice =
        closeNum !== null
          ? Number((closeNum * (1.0 + effRet)).toFixed(4))
          : null;
      const predPriceChange =
        closeNum !== null ? Number((closeNum * effRet).toFixed(4)) : null;

      return {
        stock_id: st.stock_id,
        ticker: tickerStr,
        name: nameStr,
        is_xtb: isXtb,
        xtb_symbol: xtbSym,
        close: closeNum,
        predicted_price: predPrice,
        predicted_price_change: predPriceChange,
        datetime: st.datetime,
        methods_count: singleMethodPred ? 1 : hData.methods_count || 0,
        mean_predicted_return: effRet,
        mean_predicted_return_pct: effRetPct,
        median_predicted_return: effMedRet,
        median_predicted_return_pct: effMedRetPct,
        majority_direction: effDir,
        direction_agreement_ratio: effDirAgree,
        majority_vote_category: effCat,
        majority_vote_category_label: effCatLabel,
        category_agreement_ratio: effCatAgree,
        best_model_name: best?.model_name || "—",
        best_model_key: best?.model_key || "",
        best_model_return: best?.predicted_return ?? 0,
        best_model_return_pct: best?.predicted_return_pct || "—",
        best_model_category: best?.predicted_category ?? null,
        single_method_val_cat_acc:
          singleMethodPred?.val_category_accuracy ?? null,
        single_method_val_dir_acc:
          singleMethodPred?.val_direction_accuracy ?? null,
        single_method_val_mae: singleMethodPred?.val_mae ?? null,
      };
    })
    .filter((row): row is NonNullable<typeof row> => row !== null)
    .filter((row) => {
      if (xtbOnly && !row.is_xtb) {
        return false;
      }
      if (tickerSearchQuery.trim()) {
        const q = tickerSearchQuery.trim().toLowerCase();
        const match =
          row.ticker.toLowerCase().includes(q) ||
          row.name.toLowerCase().includes(q) ||
          String(row.stock_id).includes(q);
        if (!match) return false;
      }
      if (
        directionFilter !== "ALL" &&
        row.majority_direction !== directionFilter
      ) {
        return false;
      }
      if (
        categoryFilter !== "ALL" &&
        String(row.majority_vote_category) !== categoryFilter
      ) {
        return false;
      }
      return true;
    })
    .sort((a: any, b: any) => {
      const va = a[tickerSortCol];
      const vb = b[tickerSortCol];
      if (typeof va === "string" && typeof vb === "string") {
        return tickerSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      const na = Number(va ?? 0);
      const nb = Number(vb ?? 0);
      return tickerSortAsc ? na - nb : nb - na;
    });

  const currentStockClose =
    currentStock?.close !== null && currentStock?.close !== undefined
      ? Number(currentStock.close)
      : null;

  const filteredSortedMethods = [...methodsList]
    .map((m) => {
      const pRet = Number(m.predicted_return ?? 0);
      const pPrice =
        m.predicted_price !== null && m.predicted_price !== undefined
          ? Number(m.predicted_price)
          : currentStockClose !== null
          ? Number((currentStockClose * (1.0 + pRet)).toFixed(4))
          : null;
      const pChange =
        m.predicted_price_change !== null &&
        m.predicted_price_change !== undefined
          ? Number(m.predicted_price_change)
          : currentStockClose !== null
          ? Number((currentStockClose * pRet).toFixed(4))
          : null;
      return {
        ...m,
        predicted_price: pPrice,
        predicted_price_change: pChange,
      };
    })
    .filter((m) => {
      if (
        activeMethodFilter !== "ALL" &&
        m.model_key !== activeMethodFilter
      ) {
        return false;
      }
      if (methodSearchQuery.trim()) {
        const q = methodSearchQuery.trim().toLowerCase();
        if (
          !String(m.model_name).toLowerCase().includes(q) &&
          !String(m.model_key).toLowerCase().includes(q)
        ) {
          return false;
        }
      }
      if (methodTypeFilter !== "ALL" && m.model_type !== methodTypeFilter) {
        return false;
      }
      if (
        directionFilter !== "ALL" &&
        m.predicted_direction !== directionFilter
      ) {
        return false;
      }
      if (
        categoryFilter !== "ALL" &&
        String(m.predicted_category) !== categoryFilter
      ) {
        return false;
      }
      return true;
    })
    .sort((a: any, b: any) => {
      const va = a[methodSortCol];
      const vb = b[methodSortCol];
      if (typeof va === "string" && typeof vb === "string") {
        return methodSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      const na = Number(va ?? (methodSortAsc ? 9999 : -9999));
      const nb = Number(vb ?? (methodSortAsc ? 9999 : -9999));
      return methodSortAsc ? na - nb : nb - na;
    });

  const leaderboardRows: any[] = [];
  if (latestResponse?.leaderboard) {
    for (const [hKey, items] of Object.entries(latestResponse.leaderboard)) {
      if (Array.isArray(items)) {
        for (const item of items) {
          leaderboardRows.push({ ...item, hKey });
        }
      }
    }
  }

  const filteredSortedLeaderboard = [...leaderboardRows]
    .filter((r) => {
      if (activeMethodFilter !== "ALL" && r.model_key !== activeMethodFilter)
        return false;
      if (lbHorizonFilter !== "ALL" && r.hKey !== lbHorizonFilter) return false;
      if (methodTypeFilter !== "ALL" && r.model_type !== methodTypeFilter)
        return false;
      if (methodSearchQuery.trim()) {
        const q = methodSearchQuery.trim().toLowerCase();
        if (
          !String(r.model_name).toLowerCase().includes(q) &&
          !String(r.model_key).toLowerCase().includes(q)
        ) {
          return false;
        }
      }
      return true;
    })
    .sort((a: any, b: any) => {
      const va = a[lbSortCol];
      const vb = b[lbSortCol];
      if (typeof va === "string" && typeof vb === "string") {
        return lbSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      const na = Number(va ?? (lbSortAsc ? 9999 : -9999));
      const nb = Number(vb ?? (lbSortAsc ? 9999 : -9999));
      return lbSortAsc ? na - nb : nb - na;
    });

  const allTickersStats = (() => {
    if (tickerOverviewRows.length === 0) return null;
    const upCnt = tickerOverviewRows.filter(
      (r) => r.majority_direction === "UP"
    ).length;
    const downCnt = tickerOverviewRows.length - upCnt;
    const avgRet =
      tickerOverviewRows.reduce((acc, r) => acc + r.mean_predicted_return, 0) /
      tickerOverviewRows.length;
    const topBull = [...tickerOverviewRows].sort(
      (a, b) => b.mean_predicted_return - a.mean_predicted_return
    )[0];
    const topBear = [...tickerOverviewRows].sort(
      (a, b) => a.mean_predicted_return - b.mean_predicted_return
    )[0];
    const catDist: Record<number, number> = {};
    for (const r of tickerOverviewRows) {
      catDist[r.majority_vote_category] =
        (catDist[r.majority_vote_category] || 0) + 1;
    }
    return { upCnt, downCnt, avgRet, topBull, topBear, catDist };
  })();

  const fmtPct = (v: any) =>
    v !== null && v !== undefined ? `${(Number(v) * 100).toFixed(1)}%` : "—";
  const fmtNum = (v: any) =>
    v !== null && v !== undefined ? Number(v).toFixed(4) : "—";
  const fmtMoney = (v: any) =>
    v !== null && v !== undefined
      ? Number(v).toLocaleString("en-US", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        })
      : "—";

  // Simulation computed tables, active method summary & SVG Equity Curve geometry
  const simLeaderboardAll: any[] = simResponse?.leaderboard || [];
  const activeSimSummary =
    simLeaderboardAll.find((item) => item.model_key === simActiveMethodKey) ||
    simResponse?.best_method ||
    simLeaderboardAll[0] ||
    null;

  const activeSimCurve: any[] =
    (simResponse?.equity_curves_by_method &&
      simResponse.equity_curves_by_method[
        activeSimSummary?.model_key || simActiveMethodKey
      ]) ||
    [];

  const activeSimTickers: any[] =
    (simResponse?.per_ticker_by_method &&
      simResponse.per_ticker_by_method[
        activeSimSummary?.model_key || simActiveMethodKey
      ]) ||
    [];

  const activeSimTrades: any[] =
    (simResponse?.trades_by_method &&
      simResponse.trades_by_method[
        activeSimSummary?.model_key || simActiveMethodKey
      ]) ||
    [];

  const toggleSimLbSort = (col: string) => {
    if (simLbSortCol === col) {
      setSimLbSortAsc(!simLbSortAsc);
    } else {
      setSimLbSortCol(col);
      setSimLbSortAsc(col === "rank" || col === "model_name");
    }
  };

  const toggleSimTickerSort = (col: string) => {
    if (simTickerSortCol === col) {
      setSimTickerSortAsc(!simTickerSortAsc);
    } else {
      setSimTickerSortCol(col);
      setSimTickerSortAsc(col === "ticker" || col === "stock_id");
    }
  };

  const toggleSimTradeSort = (col: string) => {
    if (simTradeSortCol === col) {
      setSimTradeSortAsc(!simTradeSortAsc);
    } else {
      setSimTradeSortCol(col);
      setSimTradeSortAsc(col === "trade_id" || col === "entry_date");
    }
  };

  const sortedSimLeaderboard = [...simLeaderboardAll]
    .filter((r) => {
      if (!simSearchQuery.trim()) return true;
      const q = simSearchQuery.trim().toLowerCase();
      return (
        String(r.model_name).toLowerCase().includes(q) ||
        String(r.model_key).toLowerCase().includes(q)
      );
    })
    .sort((a: any, b: any) => {
      const va = a[simLbSortCol];
      const vb = b[simLbSortCol];
      if (typeof va === "string" && typeof vb === "string") {
        return simLbSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      const na = Number(va ?? 0);
      const nb = Number(vb ?? 0);
      return simLbSortAsc ? na - nb : nb - na;
    });

  const sortedSimTickers = [...activeSimTickers]
    .filter((r) => {
      if (!simSearchQuery.trim()) return true;
      const q = simSearchQuery.trim().toLowerCase();
      return (
        String(r.ticker).toLowerCase().includes(q) ||
        String(r.name).toLowerCase().includes(q) ||
        String(r.stock_id).includes(q)
      );
    })
    .sort((a: any, b: any) => {
      const va = a[simTickerSortCol];
      const vb = b[simTickerSortCol];
      if (typeof va === "string" && typeof vb === "string") {
        return simTickerSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      const na = Number(va ?? 0);
      const nb = Number(vb ?? 0);
      return simTickerSortAsc ? na - nb : nb - na;
    });

  const sortedSimTrades = [...activeSimTrades]
    .filter((r) => {
      if (!simSearchQuery.trim()) return true;
      const q = simSearchQuery.trim().toLowerCase();
      return (
        String(r.ticker).toLowerCase().includes(q) ||
        String(r.entry_date).toLowerCase().includes(q) ||
        String(r.exit_reason).toLowerCase().includes(q)
      );
    })
    .sort((a: any, b: any) => {
      const va = a[simTradeSortCol];
      const vb = b[simTradeSortCol];
      if (typeof va === "string" && typeof vb === "string") {
        return simTradeSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      const na = Number(va ?? 0);
      const nb = Number(vb ?? 0);
      return simTradeSortAsc ? na - nb : nb - na;
    });

  const simChartPaths = (() => {
    if (!activeSimCurve || activeSimCurve.length < 2) return null;
    const W = 760;
    const H = 100;
    const padX = 10;
    const padY = 10;
    const allVals: number[] = [];
    for (const pt of activeSimCurve) {
      if (typeof pt.gross_equity === "number") allVals.push(pt.gross_equity);
      if (typeof pt.net_equity === "number") allVals.push(pt.net_equity);
      if (typeof pt.benchmark_equity === "number")
        allVals.push(pt.benchmark_equity);
    }
    const minV = Math.min(...allVals);
    const maxV = Math.max(...allVals);
    const span = Math.max(maxV - minV, 1.0);

    const toCoords = (key: string) =>
      activeSimCurve
        .map((pt, idx) => {
          const x =
            padX +
            (idx / Math.max(1, activeSimCurve.length - 1)) * (W - 2 * padX);
          const v = Number(pt[key] ?? minV);
          const y = H - padY - ((v - minV) / span) * (H - 2 * padY);
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");

    return {
      W,
      H,
      minV,
      maxV,
      grossPoints: toCoords("gross_equity"),
      netPoints: toCoords("net_equity"),
      benchPoints: toCoords("benchmark_equity"),
      startDate: activeSimCurve[0]?.date,
      endDate: activeSimCurve[activeSimCurve.length - 1]?.date,
    };
  })();

  return (
    <div className="app-shell">
      {/* Shared Autocomplete Datalist Filtered by Active Universe (XTB vs All DB) */}
      <datalist id="tickerList">
        {activeAutocompleteTickers.map((t) => (
          <option key={t} value={t} />
        ))}
      </datalist>

      {/* 1. Compact Top Navigation Bar */}
      <header className="top-bar">
        <div className="brand">
          <span className="brand-badge">TM</span>
          <h1>TrendMarket AI</h1>
        </div>

        <nav className="nav-menu">
          <button
            className={`nav-btn ${activePage === "daily" ? "active" : ""}`}
            onClick={() => setActivePage("daily")}
            title="1. Pull Stock Prices -> 2. Calculate Indicators -> 3. Predict 1d/2d Prices -> 4. Return Best Diversified Investments with exact money to invest"
          >
            ★ Daily Routine (1→4)
          </button>
          <button
            className={`nav-btn ${activePage === "predict" ? "active" : ""}`}
            onClick={() => setActivePage("predict")}
            title="Run single-method or 29-method forecasts and inspect predicted prices across stocks"
          >
            1. Predict &amp; Compare
          </button>
          <button
            className={`nav-btn ${activePage === "train" ? "active" : ""}`}
            onClick={() => setActivePage("train")}
            title="Configure return category thresholds and trigger walk-forward model training"
          >
            2. Train &amp; Categories
          </button>
          <button
            className={`nav-btn ${activePage === "simulate" ? "active" : ""}`}
            onClick={() => setActivePage("simulate")}
            title="Backtest prediction methods with capital gains tax (Belka), broker commissions, slippage, and live day-by-day equity curves"
          >
            3. Trading &amp; Tax Simulator
          </button>
          <button
            className={`nav-btn ${activePage === "data" ? "active" : ""}`}
            onClick={() => setActivePage("data")}
            title="Pull Yfinance data, compute technical indicators, and inspect PostgreSQL tables"
          >
            4. Data &amp; Indicators
          </button>
          <button
            className={`nav-btn ${activePage === "logs" ? "active" : ""}`}
            onClick={() => setActivePage("logs")}
            title="View real-time MQTT telemetry logs and raw JSON payloads"
          >
            5. Logs &amp; JSON ({logs.length})
          </button>
        </nav>

        <div className="header-actions">
          <button
            type="button"
            className={`xtb-toggle-pill ${xtbOnly ? "active" : ""}`}
            onClick={() => setXtbOnly((prev) => !prev)}
            title="Toggle between using ONLY tradable XTB Cash Stocks (closeOnly: false) vs. all stocks in PostgreSQL across predictions, daily routine, training, and simulations"
          >
            <span>{xtbOnly ? "✓ XTB Stocks Only: ON" : "○ XTB Stocks Only: OFF"}</span>
            <span style={{ opacity: 0.85, fontWeight: 600 }}>
              ({xtbOnly ? xtbStocksCount.toLocaleString() : allDbStocksCount.toLocaleString()})
            </span>
          </button>
          <button
            className="btn btn-secondary btn-sm"
            onClick={loadConfig}
            title="Query ModelService via MQTT (GET /models/config) to synchronize active return category thresholds and available stocks"
          >
            Sync Config
          </button>
          <button
            className="btn btn-secondary btn-sm"
            onClick={fetchLatestResult}
            title="Fetch the most recent cached MQTT response from DBAccessService (GET /models/result/latest)"
          >
            Latest Reply
          </button>
        </div>
      </header>

      {/* 2. Slim Real-Time Progress & Status Strip */}
      <div className="progress-strip">
        <div className="progress-status-left">
          <span
            className={`pulse-dot ${
              progressState === "running"
                ? "running"
                : progressState === "error"
                ? "error"
                : ""
            }`}
          />
          <span dangerouslySetInnerHTML={{ __html: statusHtml }} />
        </div>

        <div className="progress-center">
          <div className="progress-track">
            <div
              className={`progress-fill ${
                progressState === "idle" ? "" : progressState
              }`}
              style={{ width: `${percent}%` }}
            />
          </div>
          <div className="progress-meta">
            <span>{elapsedSecStr}</span>
            <span className="progress-pct">{percent}%</span>
          </div>
        </div>
      </div>

      {/* 3. Main Viewport Workspace (Zero Page Overflow) */}

      {/* ==================== PAGE 0: DAILY ROUTINE (STEPS 1 -> 4) ==================== */}
      {activePage === "daily" &&
        (() => {
          const effDailyData = dailyResponse || latestResponse;
          const invPlan = effDailyData?.investment_plan || null;
          const allocations: any[] = invPlan?.allocations || [];
          const routineSteps = effDailyData?.routine_steps || {};
          const s1 = routineSteps.step1_pull_prices;
          const s2 = routineSteps.step2_calculate_indicators;
          const s3 = routineSteps.step3_predict_prices;
          const s4 = routineSteps.step4_best_investments;

          const allDailyStocks: any[] = (effDailyData?.stocks || []).filter(
            (st: any) => {
              if (xtbOnly) {
                const meta = stockMetaByTicker.get(String(st.ticker || "").toUpperCase());
                if (meta && meta.is_xtb === false) return false;
              }
              if (!dailySearchQuery.trim()) return true;
              const q = dailySearchQuery.trim().toLowerCase();
              return (
                String(st.ticker || "").toLowerCase().includes(q) ||
                String(st.name || "").toLowerCase().includes(q) ||
                String(st.stock_id || "").includes(q)
              );
            }
          );

          return (
            <div className="workspace workspace-split-wide">
              {/* Left Panel: Organized Step Cards + Sticky Footer Buttons */}
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title">
                    ★ Daily Routine Setup (Steps 1 → 4)
                  </div>
                </div>

                <div className="panel-scroll">
                  {/* XTB Tradable Universe Toggle Box */}
                  {renderXtbToggleBox()}

                  {/* Section 1: Steps 1 & 2 (Prices & Indicators) */}
                  <div className="control-section">
                    <div className="control-section-header">
                      <span>Steps 1 &amp; 2 — Data &amp; Indicators</span>
                    </div>
                    <div
                      className="checkbox-group"
                      style={{ flexDirection: "column", gap: "0.35rem" }}
                    >
                      <label className="chip-label" style={{ width: "100%" }}>
                        <input
                          type="checkbox"
                          checked={dailyPullPrices}
                          onChange={(e) => setDailyPullPrices(e.target.checked)}
                        />
                        <span>
                          <strong>1. Pull Latest Stock Prices</strong> (Yfinance)
                        </span>
                      </label>
                      {dailyPullPrices && (
                        <label
                          className="chip-label"
                          style={{
                            marginLeft: "1.1rem",
                            fontSize: "0.71rem",
                            width: "calc(100% - 1.1rem)",
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={dailyPullAllStocks}
                            onChange={(e) =>
                              setDailyPullAllStocks(e.target.checked)
                            }
                          />
                          <span>
                            Pull all registered DB tickers (unchecked = active stocks)
                          </span>
                        </label>
                      )}
                      <label className="chip-label" style={{ width: "100%" }}>
                        <input
                          type="checkbox"
                          checked={dailyCalcIndicators}
                          onChange={(e) =>
                            setDailyCalcIndicators(e.target.checked)
                          }
                        />
                        <span>
                          <strong>2. Calculate Technical Indicators</strong>
                        </span>
                      </label>
                    </div>
                  </div>

                  {/* Section 2: Step 3 (Prediction Horizon & Model Strategy) */}
                  <div className="control-section">
                    <div className="control-section-header">
                      <span>Step 3 — 1d &amp; 2d Price Prediction</span>
                    </div>
                    <div className="form-group">
                      <label>Prediction Model Strategy</label>
                      <select
                        value={dailyModel}
                        onChange={(e) => setDailyModel(e.target.value)}
                      >
                        {renderGroupedModelOptions(
                          "★ All 29 Models (Multi-Model Consensus)"
                        )}
                      </select>
                    </div>
                    <div className="form-group">
                      <label>Horizon Ranking Signal</label>
                      <select
                        value={dailyRankingHorizon}
                        onChange={(e) =>
                          setDailyRankingHorizon(
                            e.target.value as "combined_1d_2d" | "2d" | "1d"
                          )
                        }
                      >
                        <option value="combined_1d_2d">
                          Combined 1d + 2d Confirmation (Recommended)
                        </option>
                        <option value="2d">2-Day Ahead Return Signal (2d)</option>
                        <option value="1d">1-Day Ahead Return Signal (1d)</option>
                      </select>
                    </div>
                  </div>

                  {/* Section 3: Step 4 (Budget & Diversification Rules) */}
                  <div className="control-section">
                    <div className="control-section-header">
                      <span>Step 4 — Budget &amp; Diversification</span>
                    </div>
                    <div className="row-2">
                      <div className="form-group">
                        <label>Total Budget (PLN)</label>
                        <input
                          type="number"
                          step="500"
                          value={dailyBudget}
                          onChange={(e) => setDailyBudget(e.target.value)}
                        />
                      </div>
                      <div className="form-group">
                        <label>Sizing Mode</label>
                        <select
                          value={dailyAllocMode}
                          onChange={(e) =>
                            setDailyAllocMode(
                              e.target.value as
                                | "weighted"
                                | "equal"
                                | "inverse_volatility"
                            )
                          }
                        >
                          <option value="weighted">Return-Weighted</option>
                          <option value="equal">Equal-Weight</option>
                          <option value="inverse_volatility">
                            Inverse Volatility
                          </option>
                        </select>
                      </div>
                    </div>

                    <div className="row-2">
                      <div className="form-group">
                        <label>Top-K Stocks</label>
                        <input
                          type="number"
                          min="1"
                          max="25"
                          value={dailyTopK}
                          onChange={(e) => setDailyTopK(e.target.value)}
                          title="Maximum number of diversified stocks to invest in"
                        />
                      </div>
                      <div className="form-group">
                        <label>Max % Per Stock Cap</label>
                        <input
                          type="number"
                          min="5"
                          max="100"
                          step="5"
                          value={dailyMaxAllocPct}
                          onChange={(e) => setDailyMaxAllocPct(e.target.value)}
                          title="Strict maximum % of budget allowed in any single stock (e.g. 25%)"
                        />
                      </div>
                    </div>
                  </div>

                  {/* Section 4: Collapsible Filters, Broker Fees & Share Rounding */}
                  <div className="control-section" style={{ marginBottom: 0 }}>
                    <div
                      className={`control-section-header clickable ${
                        dailyShowAdvFees ? "open" : ""
                      }`}
                      onClick={() => setDailyShowAdvFees((p) => !p)}
                    >
                      <span>Entry Thresholds &amp; Broker Fees</span>
                      <span>{dailyShowAdvFees ? "▾ Hide" : "▸ Configure"}</span>
                    </div>
                    {dailyShowAdvFees && (
                      <>
                        <div className="row-2">
                          <div className="form-group">
                            <label>Min Pred Return %</label>
                            <input
                              type="number"
                              step="0.1"
                              value={dailyMinReturnPct}
                              onChange={(e) =>
                                setDailyMinReturnPct(e.target.value)
                              }
                            />
                          </div>
                          <div className="form-group">
                            <label>Min Category</label>
                            <select
                              value={dailyMinCategory}
                              onChange={(e) =>
                                setDailyMinCategory(e.target.value)
                              }
                            >
                              {categoryBins.map((b) => (
                                <option key={b.id} value={String(b.id)}>
                                  Cat ≥ {b.id}
                                </option>
                              ))}
                            </select>
                          </div>
                        </div>

                        <div className="form-group">
                          <label>Broker Fee &amp; Tax Preset</label>
                          <select
                            value={dailyPreset}
                            onChange={(e) => setDailyPreset(e.target.value)}
                          >
                            <option value="gpw_standard">
                              🇵🇱 GPW Standard (19% Tax + 0.19% Fee)
                            </option>
                            <option value="zero_commission">
                              ⚡ XTB / Zero-Commission (19% Tax + 0.10% Spread)
                            </option>
                            <option value="ike_ikze_tax_free">
                              🛡 IKE / IKZE Tax-Free (0% Tax + 0.19% Fee)
                            </option>
                            <option value="foreign_fx_broker">
                              🌍 Foreign + FX (19% Tax + 0.50% FX)
                            </option>
                            <option value="zero_friction">
                              🔬 Zero Friction Baseline (0% Tax / 0% Fee)
                            </option>
                          </select>
                        </div>

                        <div className="checkbox-group">
                          <label className="chip-label">
                            <input
                              type="checkbox"
                              checked={dailyRoundWholeShares}
                              onChange={(e) =>
                                setDailyRoundWholeShares(e.target.checked)
                              }
                            />
                            <span>Whole Shares Only</span>
                          </label>
                          <label className="chip-label">
                            <input
                              type="checkbox"
                              checked={dailyFilterUnprofitable}
                              onChange={(e) =>
                                setDailyFilterUnprofitable(e.target.checked)
                              }
                            />
                            <span>Skip Trades Below Fees</span>
                          </label>
                        </div>
                      </>
                    )}
                  </div>
                </div>

                {/* Sticky Footer Action Buttons — Always Visible */}
                <div className="panel-footer-sticky">
                  <button
                    className="btn btn-primary"
                    style={{ width: "100%", padding: "0.52rem" }}
                    onClick={() => runDailyRoutine(false)}
                    title="Execute Steps 1 → 4: Pull Prices -> Calculate Indicators -> Predict 1d/2d -> Compute Diversified Investment Plan"
                  >
                    ▶ Run Full Daily Routine (Steps 1 → 4)
                  </button>
                  <button
                    className="btn btn-purple"
                    style={{ width: "100%" }}
                    onClick={() => runDailyRoutine(true)}
                    title="Skip price pulling & indicator recalculation and immediately run Steps 3 & 4 on existing database data"
                  >
                    ⚡ Quick Run: Predict &amp; Allocate (Steps 3 → 4)
                  </button>
                </div>
              </div>

              {/* Right Panel: 4-Step Pipeline Status, Diversified Allocations & All 1d/2d Predictions */}
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title">
                    <span>Diversified Investment Plan</span>
                    {xtbOnly && (
                      <span className="xtb-badge" title="Filtered to XTB tradable cash stocks">
                        XTB UNIVERSE
                      </span>
                    )}
                  </div>
                  <div className="sub-tabs">
                    <button
                      className={`sub-tab-btn ${
                        dailySubTab === "investments" ? "active" : ""
                      }`}
                      onClick={() => setDailySubTab("investments")}
                    >
                      4. Best Investments ({allocations.length})
                    </button>
                    <button
                      className={`sub-tab-btn ${
                        dailySubTab === "all_predictions" ? "active" : ""
                      }`}
                      onClick={() => setDailySubTab("all_predictions")}
                    >
                      3. All 1d &amp; 2d Predictions ({allDailyStocks.length})
                    </button>
                  </div>
                </div>

                {/* Compact 4-Step Pipeline Status Bar */}
                <div className="pipeline-steps-bar">
                  <div className="stat-box">
                    <div className="stat-label">1. Pull Stock Prices</div>
                    <div className="stat-value" style={{ fontSize: "0.8rem" }}>
                      {s1
                        ? s1.status === "skipped"
                          ? "Skipped (Using DB)"
                          : `${s1.sent ?? 0} Updated / ${s1.skipped ?? 0} Sync`
                        : "Ready"}
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">2. Technical Indicators</div>
                    <div className="stat-value" style={{ fontSize: "0.8rem" }}>
                      {s2
                        ? s2.status === "skipped"
                          ? "Skipped (Using DB)"
                          : `${s2.tickers_updated ?? 0} Updated (${
                              s2.records_persisted ?? 0
                            } rows)`
                        : "Ready"}
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">3. Predict 1d &amp; 2d</div>
                    <div className="stat-value" style={{ fontSize: "0.8rem" }}>
                      {effDailyData?.stocks
                        ? `${allDailyStocks.length} Stocks Forecasted`
                        : s3
                        ? `${s3.stocks_predicted ?? 0} Stocks`
                        : "Ready"}
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="stat-label">4. Diversified Picks</div>
                    <div
                      className="stat-value"
                      style={{ fontSize: "0.8rem", color: "var(--green)" }}
                    >
                      {invPlan
                        ? `${invPlan.positions_count} Picks (${invPlan.allocation_utilization_pct}% Invested)`
                        : s4
                        ? `${s4.recommended_positions ?? 0} Picks`
                        : "Ready"}
                    </div>
                  </div>
                </div>

                {/* Capital Allocation Summary KPI Strip */}
                {invPlan && (
                  <div className="kpi-grid-5">
                    <div className="stat-box">
                      <div className="stat-label">Total Budget</div>
                      <div className="stat-value">{fmtMoney(invPlan.budget)}</div>
                      <div className="stat-sub">
                        Cap: Max {invPlan.max_allocation_pct}% / stock
                      </div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Money to Invest</div>
                      <div
                        className="stat-value"
                        style={{ color: "var(--accent)" }}
                      >
                        {fmtMoney(invPlan.total_allocated_capital)}
                      </div>
                      <div className="stat-sub">
                        {invPlan.allocation_utilization_pct}% utilized across{" "}
                        {invPlan.positions_count} stock(s)
                      </div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Cash Reserve</div>
                      <div className="stat-value">
                        {fmtMoney(invPlan.unallocated_cash)}
                      </div>
                      <div className="stat-sub">Kept safely in cash</div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Expected Gross Profit</div>
                      <div className="stat-value">
                        {invPlan.expected_portfolio_gross_profit >= 0 ? "+" : ""}
                        {fmtMoney(invPlan.expected_portfolio_gross_profit)}
                      </div>
                      <div className="stat-sub">
                        Est. Fees: {fmtMoney(invPlan.total_estimated_fees)}
                      </div>
                    </div>
                    <div className="stat-box">
                      <div className="stat-label">Expected Net Profit</div>
                      <div
                        className="stat-value"
                        style={{
                          color:
                            invPlan.expected_portfolio_net_profit >= 0
                              ? "var(--green)"
                              : "var(--red)",
                        }}
                      >
                        {invPlan.expected_portfolio_net_profit >= 0 ? "+" : ""}
                        {fmtMoney(invPlan.expected_portfolio_net_profit)} (
                        {invPlan.expected_portfolio_net_return_pct >= 0
                          ? "+"
                          : ""}
                        {invPlan.expected_portfolio_net_return_pct}%)
                      </div>
                      <div className="stat-sub">After broker fees &amp; tax</div>
                    </div>
                  </div>
                )}

                {invPlan?.diversification_note && (
                  <div
                    style={{
                      padding: "0.35rem 0.65rem",
                      marginBottom: "0.45rem",
                      borderRadius: "0.38rem",
                      fontSize: "0.75rem",
                      background: "rgba(56, 189, 248, 0.08)",
                      border: "1px solid rgba(56, 189, 248, 0.25)",
                      flexShrink: 0,
                    }}
                  >
                    <strong>Strategy Summary:</strong>{" "}
                    {invPlan.diversification_note}
                  </div>
                )}

                {/* Sub-tab 1: Recommended Diversified Investments Table */}
                {dailySubTab === "investments" && (
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          <th>Rank</th>
                          <th>Ticker</th>
                          <th>Company</th>
                          <th>Close Price</th>
                          <th>1d Pred Price (%)</th>
                          <th>2d Pred Price (%)</th>
                          <th>20d Vol</th>
                          <th>Weight %</th>
                          <th>Shares</th>
                          <th>Money to Invest</th>
                          <th>Est. Fees</th>
                          <th>Exp. Net Profit</th>
                        </tr>
                      </thead>
                      <tbody>
                        {allocations.length === 0 ? (
                          <tr>
                            <td
                              colSpan={12}
                              className="muted"
                              style={{
                                textAlign: "center",
                                padding: "2rem",
                                whiteSpace: "normal",
                              }}
                            >
                              {invPlan
                                ? invPlan.diversification_note
                                : "Click 'Run Full Daily Routine (Steps 1 → 4)' or 'Quick Run (Steps 3 → 4)' on the left to generate your diversified investment plan."}
                            </td>
                          </tr>
                        ) : (
                          allocations.map((item: any) => {
                            const meta = stockMetaByTicker.get(
                              String(item.ticker || "").toUpperCase()
                            );
                            return (
                              <tr key={item.stock_id}>
                                <td>
                                  <strong>#{item.rank}</strong>
                                </td>
                                <td>
                                  <div
                                    style={{
                                      display: "inline-flex",
                                      alignItems: "center",
                                      gap: "0.35rem",
                                    }}
                                  >
                                    <strong>{item.ticker}</strong>
                                    {(meta?.is_xtb !== false || xtbOnly) && (
                                      <span className="xtb-badge">
                                        {meta?.xtb_symbol || "XTB"}
                                      </span>
                                    )}
                                  </div>
                                </td>
                                <td
                                  className="cell-truncate"
                                  title={item.name || item.ticker}
                                >
                                  {item.name}
                                </td>
                                <td>{fmtMoney(item.current_price)}</td>
                                <td
                                  className={
                                    item.predicted_return_1d >= 0
                                      ? "dir-up"
                                      : "dir-down"
                                  }
                                >
                                  <strong>
                                    {fmtMoney(item.predicted_price_1d)}
                                  </strong>{" "}
                                  ({item.predicted_return_1d_pct})
                                </td>
                                <td
                                  className={
                                    item.predicted_return_2d >= 0
                                      ? "dir-up"
                                      : "dir-down"
                                  }
                                >
                                  <strong>
                                    {fmtMoney(item.predicted_price_2d)}
                                  </strong>{" "}
                                  ({item.predicted_return_2d_pct})
                                </td>
                                <td>{item.volatility_20d_pct}%</td>
                                <td>
                                  <strong>{item.target_weight_pct}%</strong>
                                </td>
                                <td>
                                  <strong>{item.shares}</strong>
                                </td>
                                <td
                                  style={{
                                    color: "var(--accent)",
                                    fontWeight: 700,
                                  }}
                                >
                                  {fmtMoney(item.allocated_capital)} PLN
                                </td>
                                <td className="muted">
                                  {fmtMoney(item.estimated_round_trip_fee)}
                                </td>
                                <td
                                  className={
                                    item.expected_net_profit >= 0
                                      ? "dir-up"
                                      : "dir-down"
                                  }
                                >
                                  <strong>
                                    {item.expected_net_profit >= 0 ? "+" : ""}
                                    {fmtMoney(item.expected_net_profit)} PLN (
                                    {item.expected_net_return_pct >= 0
                                      ? "+"
                                      : ""}
                                    {item.expected_net_return_pct}%)
                                  </strong>
                                </td>
                              </tr>
                            );
                          })
                        )}
                      </tbody>
                    </table>
                  </div>
                )}

                {/* Sub-tab 2: All Predicted Stocks (1d & 2d side-by-side) */}
                {dailySubTab === "all_predictions" && (
                  <>
                    <div className="table-toolbar">
                      <div className="table-toolbar-left">
                        <input
                          type="text"
                          className="toolbar-input"
                          placeholder="Search ticker or company..."
                          value={dailySearchQuery}
                          onChange={(e) => setDailySearchQuery(e.target.value)}
                        />
                        <span className="muted">
                          Showing {allDailyStocks.length} stock(s)
                        </span>
                      </div>
                    </div>
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Ticker</th>
                            <th>Company</th>
                            <th>Date</th>
                            <th>Close</th>
                            <th>1d Pred Price</th>
                            <th>1d Return %</th>
                            <th>1d Category</th>
                            <th>2d Pred Price</th>
                            <th>2d Return %</th>
                            <th>2d Category</th>
                            <th>20d Vol</th>
                          </tr>
                        </thead>
                        <tbody>
                          {allDailyStocks.length === 0 ? (
                            <tr>
                              <td
                                colSpan={11}
                                className="muted"
                                style={{ textAlign: "center", padding: "2rem" }}
                              >
                                No predictions loaded yet. Run the Daily Routine
                                on the left.
                              </td>
                            </tr>
                          ) : (
                            allDailyStocks.map((st: any) => {
                              const h1 = st.horizons?.["1d"] || {};
                              const h2 = st.horizons?.["2d"] || {};
                              const c1 = h1.consensus || {};
                              const c2 = h2.consensus || {};
                              const r1 = c1.mean_predicted_return ?? 0;
                              const r2 = c2.mean_predicted_return ?? 0;
                              const meta = stockMetaByTicker.get(
                                String(st.ticker || "").toUpperCase()
                              );
                              return (
                                <tr key={st.stock_id}>
                                  <td>
                                    <div
                                      style={{
                                        display: "inline-flex",
                                        alignItems: "center",
                                        gap: "0.35rem",
                                      }}
                                    >
                                      <strong>{st.ticker}</strong>
                                      {(meta?.is_xtb !== false || xtbOnly) && (
                                        <span className="xtb-badge">XTB</span>
                                      )}
                                    </div>
                                  </td>
                                  <td
                                    className="cell-truncate"
                                    title={st.name || st.ticker}
                                  >
                                    {st.name}
                                  </td>
                                  <td>{st.datetime}</td>
                                  <td>{fmtMoney(st.close)}</td>
                                  <td>
                                    <strong>
                                      {fmtMoney(c1.mean_predicted_price)}
                                    </strong>
                                  </td>
                                  <td
                                    className={r1 >= 0 ? "dir-up" : "dir-down"}
                                  >
                                    {c1.mean_predicted_return_pct || "—"}
                                  </td>
                                  <td>{c1.category_from_mean_label || "—"}</td>
                                  <td>
                                    <strong>
                                      {fmtMoney(c2.mean_predicted_price)}
                                    </strong>
                                  </td>
                                  <td
                                    className={r2 >= 0 ? "dir-up" : "dir-down"}
                                  >
                                    {c2.mean_predicted_return_pct || "—"}
                                  </td>
                                  <td>{c2.category_from_mean_label || "—"}</td>
                                  <td>
                                    {st.volatility_20d
                                      ? `${(
                                          Number(st.volatility_20d) * 100
                                        ).toFixed(2)}%`
                                      : "—"}
                                  </td>
                                </tr>
                              );
                            })
                          )}
                        </tbody>
                      </table>
                    </div>
                  </>
                )}
              </div>
            </div>
          );
        })()}

      {/* ==================== PAGE 1: PREDICT & COMPARE ==================== */}
      {activePage === "predict" && (
        <div className="workspace workspace-split">
          {/* Left Control Panel */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">Prediction Controls</div>
            </div>
            <div className="panel-scroll">
              {renderXtbToggleBox()}

              <div className="control-section">
                <div className="control-section-header">
                  <span>Target Stock / Universe</span>
                  {(tickerInput || stockIdInput) && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      style={{ padding: "0.1rem 0.4rem", fontSize: "0.66rem" }}
                      onClick={() => {
                        setTickerInput("");
                        setStockIdInput("");
                      }}
                    >
                      ✕ Clear (All)
                    </button>
                  )}
                </div>

                <div className="row-2" style={{ marginBottom: "0.45rem" }}>
                  <div>
                    <label>Ticker (Empty = ALL)</label>
                    <input
                      type="text"
                      list="tickerList"
                      placeholder={
                        xtbOnly ? "All XTB (or AAPL)" : "All DB (or AAPL)"
                      }
                      value={tickerInput}
                      onChange={(e) => {
                        const val = e.target.value;
                        setTickerInput(val);
                        const found = availableStocksMeta.find(
                          (s) =>
                            s.ticker.toLowerCase() === val.trim().toLowerCase()
                        );
                        setStockIdInput(found ? String(found.stock_id) : "");
                      }}
                    />
                  </div>
                  <div>
                    <label>Or Stock ID</label>
                    <input
                      type="number"
                      placeholder="Empty = ALL"
                      value={stockIdInput}
                      onChange={(e) => {
                        const val = e.target.value;
                        setStockIdInput(val);
                        const found = availableStocksMeta.find(
                          (s) => String(s.stock_id) === val.trim()
                        );
                        setTickerInput(found ? found.ticker : "");
                      }}
                    />
                  </div>
                </div>

                {!tickerInput.trim() && !stockIdInput.trim() && (
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.45rem",
                    }}
                  >
                    <span className="muted" style={{ fontSize: "0.7rem" }}>
                      Scope:{" "}
                      <strong style={{ color: "var(--accent)" }}>
                        {xtbOnly
                          ? `XTB Stocks (${xtbStocksCount.toLocaleString()})`
                          : `All DB (${allDbStocksCount.toLocaleString()})`}
                      </strong>
                    </span>
                    <input
                      type="number"
                      placeholder="Max Limit (All)"
                      value={maxStocksPredict}
                      onChange={(e) => setMaxStocksPredict(e.target.value)}
                      style={{
                        width: "125px",
                        padding: "0.24rem 0.45rem",
                        fontSize: "0.72rem",
                      }}
                    />
                  </div>
                )}
              </div>

              <div className="control-section">
                <div className="control-section-header">
                  <span>Horizons &amp; Method</span>
                </div>
                <div className="form-group">
                  <label>Horizons (Days Ahead)</label>
                  <div className="checkbox-group">
                    {[
                      { h: 1, label: "1d" },
                      { h: 2, label: "2d" },
                      { h: 3, label: "3d" },
                      { h: 5, label: "5d" },
                      { h: 7, label: "7d" },
                      { h: 10, label: "10d" },
                    ].map(({ h, label }) => (
                      <label key={h} className="chip-label">
                        <input
                          type="checkbox"
                          checked={selectedHorizons.includes(h)}
                          onChange={() => toggleHorizon(h)}
                        />{" "}
                        {label}
                      </label>
                    ))}
                  </div>
                </div>

                <div className="form-group">
                  <label>Prediction Method</label>
                  <select
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                  >
                    {renderGroupedModelOptions("★ Compare ALL 29 Methods")}
                  </select>
                </div>
              </div>

              <div className="control-section" style={{ marginBottom: 0 }}>
                <div className="control-section-header">
                  <span>Return Categories (1..{numCategories})</span>
                </div>
                <div className="category-pills" style={{ marginTop: 0 }}>
                  {categoryBins.map((b) => (
                    <div key={b.id} className={`cat-badge ${b.cls}`}>
                      <span>Cat {b.id}</span>
                      <span>{b.label}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="panel-footer-sticky">
              <div className="btn-group">
                <button
                  className="btn btn-primary"
                  onClick={() => runSingleOrSelectedPrediction()}
                >
                  {tickerInput.trim() || stockIdInput.trim()
                    ? "▶ Predict Ticker"
                    : "▶ Predict All"}
                </button>
                <button
                  className="btn btn-purple"
                  onClick={() => runCompareAllMethods()}
                >
                  ★ Compare All 29
                </button>
              </div>
            </div>
          </div>

          {/* Right Results Panel */}
          <div className="panel">
            <div className="panel-header">
              <div className="sub-tabs">
                {availableHorizonKeys.map((hk) => (
                  <button
                    key={hk}
                    className={`sub-tab-btn ${
                      predictSubTab === hk ? "active" : ""
                    }`}
                    onClick={() => setPredictSubTab(hk)}
                  >
                    Day {parseInt(hk, 10)} Forecast ({hk})
                  </button>
                ))}
                <button
                  className={`sub-tab-btn ${
                    predictSubTab === "leaderboard" ? "active" : ""
                  }`}
                  onClick={() => setPredictSubTab("leaderboard")}
                >
                  Accuracy Leaderboard ({leaderboardRows.length})
                </button>
              </div>

              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "0.4rem",
                  flexWrap: "wrap",
                }}
              >
                {stocksList.length > 0 && predictSubTab !== "leaderboard" && (
                  <>
                    <button
                      type="button"
                      className={`sub-tab-btn ${
                        tableViewMode === "tickers" ? "active" : ""
                      }`}
                      onClick={() => setTableViewMode("tickers")}
                    >
                      {selectedSingleMethodMeta
                        ? `All Tickers • ${selectedSingleMethodMeta.model_name} (${tickerOverviewRows.length})`
                        : `All Tickers (${tickerOverviewRows.length})`}
                    </button>
                    <button
                      type="button"
                      className={`sub-tab-btn ${
                        tableViewMode === "methods" ? "active" : ""
                      }`}
                      onClick={() => setTableViewMode("methods")}
                    >
                      Single Ticker Methods ({methodsList.length})
                    </button>
                  </>
                )}
              </div>
            </div>

            {predictSubTab !== "leaderboard" ? (
              <>
                <div className="table-toolbar">
                  <div className="table-toolbar-left">
                    <select
                      className="toolbar-select"
                      value={
                        tableViewMode === "tickers"
                          ? "ALL_TICKERS_OVERVIEW"
                          : String(currentStock?.stock_id || "")
                      }
                      onChange={(e) => {
                        const val = e.target.value;
                        if (val === "ALL_TICKERS_OVERVIEW") {
                          setTableViewMode("tickers");
                        } else {
                          const sid = parseInt(val, 10);
                          setActiveStockId(sid);
                          setTableViewMode("methods");
                        }
                      }}
                    >
                      <option value="ALL_TICKERS_OVERVIEW">
                        ★ All Predicted Tickers ({tickerOverviewRows.length})
                      </option>
                      {stocksList.map((st) => {
                        const hInfo = st.horizons?.[predictSubTab]?.consensus;
                        const tName = st.ticker || `ID#${st.stock_id}`;
                        const retStr = hInfo?.mean_predicted_return_pct || "";
                        return (
                          <option key={st.stock_id} value={String(st.stock_id)}>
                            {tName} (#{st.stock_id}){" "}
                            {retStr ? `• ${retStr}` : ""}
                          </option>
                        );
                      })}
                    </select>

                    <select
                      className="toolbar-select"
                      value={activeMethodFilter}
                      onChange={(e) => {
                        const val = e.target.value;
                        setActiveMethodFilter(val);
                        if (val !== "ALL" && stocksList.length > 1) {
                          setTableViewMode("tickers");
                        }
                      }}
                    >
                      <option value="ALL">
                        ★ All Methods ({availableMethodsInResult.length || 29})
                      </option>
                      {availableMethodsInResult.map((m) => (
                        <option key={m.model_key} value={m.model_key}>
                          {m.model_name} (
                          {m.model_type === "classification" ? "CLF" : "REG"})
                        </option>
                      ))}
                    </select>

                    {tableViewMode === "tickers" ? (
                      <input
                        type="text"
                        className="toolbar-input"
                        placeholder="Search ticker or name..."
                        value={tickerSearchQuery}
                        onChange={(e) => setTickerSearchQuery(e.target.value)}
                      />
                    ) : (
                      <>
                        <input
                          type="text"
                          className="toolbar-input"
                          placeholder="Search method..."
                          value={methodSearchQuery}
                          onChange={(e) => setMethodSearchQuery(e.target.value)}
                        />
                        <select
                          className="toolbar-select"
                          value={methodTypeFilter}
                          onChange={(e) => setMethodTypeFilter(e.target.value)}
                        >
                          <option value="ALL">All Types (REG+CLF)</option>
                          <option value="regression">Regressors (REG)</option>
                          <option value="classification">
                            Classifiers (CLF)
                          </option>
                        </select>
                      </>
                    )}

                    <select
                      className="toolbar-select"
                      value={directionFilter}
                      onChange={(e) => setDirectionFilter(e.target.value)}
                    >
                      <option value="ALL">All Directions</option>
                      <option value="UP">UP Only</option>
                      <option value="DOWN">DOWN Only</option>
                    </select>

                    <select
                      className="toolbar-select"
                      value={categoryFilter}
                      onChange={(e) => setCategoryFilter(e.target.value)}
                    >
                      <option value="ALL">
                        All Categories (1..{numCategories})
                      </option>
                      {categoryBins.map((b) => (
                        <option key={b.id} value={String(b.id)}>
                          Cat {b.id}: {b.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="table-toolbar-right">
                    {(tickerSearchQuery ||
                      methodSearchQuery ||
                      activeMethodFilter !== "ALL" ||
                      directionFilter !== "ALL" ||
                      categoryFilter !== "ALL" ||
                      methodTypeFilter !== "ALL") && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          setTickerSearchQuery("");
                          setMethodSearchQuery("");
                          setActiveMethodFilter("ALL");
                          setDirectionFilter("ALL");
                          setCategoryFilter("ALL");
                          setMethodTypeFilter("ALL");
                        }}
                      >
                        Reset Filters
                      </button>
                    )}
                    {tableViewMode === "methods" && stocksList.length > 1 && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => setTableViewMode("tickers")}
                      >
                        ← Back to All Tickers
                      </button>
                    )}
                  </div>
                </div>

                {tableViewMode === "tickers" ? (
                  <>
                    <div className="consensus-grid">
                      <div className="stat-box">
                        <div className="stat-label">Predicted Tickers</div>
                        <div className="stat-value">
                          {tickerOverviewRows.length}{" "}
                          <span className="muted">/ {stocksList.length}</span>
                        </div>
                        <div className="stat-sub">
                          {xtbOnly ? "XTB Tradable Universe" : "All DB Stocks"}
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">Market Mean Return</div>
                        <div className="stat-value">
                          {allTickersStats ? (
                            <span
                              className={
                                allTickersStats.avgRet >= 0
                                  ? "dir-up"
                                  : "dir-down"
                              }
                            >
                              {allTickersStats.avgRet >= 0 ? "+" : ""}
                              {(allTickersStats.avgRet * 100).toFixed(2)}%
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          UP: {allTickersStats?.upCnt || 0} | DOWN:{" "}
                          {allTickersStats?.downCnt || 0}
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">Top Bullish Ticker</div>
                        <div className="stat-value">
                          {allTickersStats?.topBull ? (
                            <span className="dir-up">
                              {allTickersStats.topBull.ticker} (
                              {allTickersStats.topBull.mean_predicted_return_pct}
                              )
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          {allTickersStats?.topBull
                            ?.majority_vote_category_label || "—"}
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">Top Bearish Ticker</div>
                        <div className="stat-value">
                          {allTickersStats?.topBear ? (
                            <span className="dir-down">
                              {allTickersStats.topBear.ticker} (
                              {allTickersStats.topBear.mean_predicted_return_pct}
                              )
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          {allTickersStats?.topBear
                            ?.majority_vote_category_label || "—"}
                        </div>
                      </div>
                    </div>

                    <div className="vote-bars">
                      {categoryBins.map((b) => {
                        const cnt = allTickersStats?.catDist?.[b.id] || 0;
                        return (
                          <span
                            key={b.id}
                            className={`cat-badge ${b.cls}`}
                            style={{ cursor: "pointer" }}
                            onClick={() =>
                              setCategoryFilter((prev) =>
                                prev === String(b.id) ? "ALL" : String(b.id)
                              )
                            }
                          >
                            <span>{b.label}</span>
                            <strong>{cnt}</strong>
                          </span>
                        );
                      })}
                    </div>

                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "ticker"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() => toggleTickerSort("ticker")}
                            >
                              Ticker
                              {sortArrow(
                                tickerSortCol,
                                "ticker",
                                tickerSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "datetime"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() => toggleTickerSort("datetime")}
                            >
                              Session
                              {sortArrow(
                                tickerSortCol,
                                "datetime",
                                tickerSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "close" ? "sorted-active" : ""
                              }`}
                              onClick={() => toggleTickerSort("close")}
                            >
                              Close
                              {sortArrow(tickerSortCol, "close", tickerSortAsc)}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "predicted_price"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleTickerSort("predicted_price")
                              }
                            >
                              Pred Price
                              {sortArrow(
                                tickerSortCol,
                                "predicted_price",
                                tickerSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "predicted_price_change"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleTickerSort("predicted_price_change")
                              }
                            >
                              Price Δ
                              {sortArrow(
                                tickerSortCol,
                                "predicted_price_change",
                                tickerSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "mean_predicted_return"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleTickerSort("mean_predicted_return")
                              }
                            >
                              {selectedSingleMethodMeta
                                ? "Pred Return"
                                : "Mean Return"}
                              {sortArrow(
                                tickerSortCol,
                                "mean_predicted_return",
                                tickerSortAsc
                              )}
                            </th>
                            {!selectedSingleMethodMeta && (
                              <th
                                className={`sortable-th ${
                                  tickerSortCol === "median_predicted_return"
                                    ? "sorted-active"
                                    : ""
                                }`}
                                onClick={() =>
                                  toggleTickerSort("median_predicted_return")
                                }
                              >
                                Median Return
                                {sortArrow(
                                  tickerSortCol,
                                  "median_predicted_return",
                                  tickerSortAsc
                                )}
                              </th>
                            )}
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "majority_direction"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleTickerSort("majority_direction")
                              }
                            >
                              Dir
                              {sortArrow(
                                tickerSortCol,
                                "majority_direction",
                                tickerSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "majority_vote_category"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleTickerSort("majority_vote_category")
                              }
                            >
                              Category
                              {sortArrow(
                                tickerSortCol,
                                "majority_vote_category",
                                tickerSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "best_model_return"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleTickerSort("best_model_return")
                              }
                            >
                              Best Pick
                              {sortArrow(
                                tickerSortCol,
                                "best_model_return",
                                tickerSortAsc
                              )}
                            </th>
                            <th>Actions</th>
                          </tr>
                        </thead>
                        <tbody>
                          {tickerOverviewRows.length === 0 ? (
                            <tr>
                              <td
                                colSpan={11}
                                className="muted"
                                style={{ textAlign: "center", padding: "2rem" }}
                              >
                                {stocksList.length === 0
                                  ? 'Click "Predict All" or "Compare All 29" on the left to run forecasts.'
                                  : "No tickers match the active filters."}
                              </td>
                            </tr>
                          ) : (
                            tickerOverviewRows.map((r) => {
                              const retClass =
                                r.mean_predicted_return >= 0
                                  ? "dir-up"
                                  : "dir-down";
                              const medClass =
                                r.median_predicted_return >= 0
                                  ? "dir-up"
                                  : "dir-down";
                              const dirClass =
                                r.majority_direction === "UP"
                                  ? "dir-up"
                                  : "dir-down";
                              const catClass = getCategoryClass(
                                r.majority_vote_category,
                                numCategories
                              );
                              const isSelected = r.stock_id === activeStockId;

                              return (
                                <tr
                                  key={r.stock_id}
                                  className={`clickable-row ${
                                    isSelected ? "selected-row" : ""
                                  }`}
                                  onClick={() => {
                                    setActiveStockId(r.stock_id);
                                    setTableViewMode("methods");
                                  }}
                                >
                                  <td>
                                    <div
                                      style={{
                                        display: "inline-flex",
                                        alignItems: "center",
                                        gap: "0.35rem",
                                      }}
                                    >
                                      <strong>{r.ticker}</strong>
                                      {r.is_xtb && (
                                        <span className="xtb-badge">XTB</span>
                                      )}
                                    </div>
                                    {r.name && r.name !== r.ticker && (
                                      <div
                                        className="muted cell-truncate"
                                        style={{ fontSize: "0.67rem" }}
                                        title={r.name}
                                      >
                                        {r.name}
                                      </div>
                                    )}
                                  </td>
                                  <td>{r.datetime}</td>
                                  <td>
                                    {r.close !== null
                                      ? Number(r.close).toFixed(2)
                                      : "—"}
                                  </td>
                                  <td className={retClass}>
                                    <strong>
                                      {r.predicted_price !== null
                                        ? Number(r.predicted_price).toFixed(2)
                                        : "—"}
                                    </strong>
                                  </td>
                                  <td className={retClass}>
                                    {r.predicted_price_change !== null
                                      ? `${
                                          r.predicted_price_change >= 0
                                            ? "+"
                                            : ""
                                        }${Number(
                                          r.predicted_price_change
                                        ).toFixed(2)}`
                                      : "—"}
                                  </td>
                                  <td className={retClass}>
                                    {r.mean_predicted_return_pct}
                                  </td>
                                  {!selectedSingleMethodMeta && (
                                    <td className={medClass}>
                                      {r.median_predicted_return_pct}
                                    </td>
                                  )}
                                  <td className={dirClass}>
                                    {r.majority_direction} (
                                    {(
                                      r.direction_agreement_ratio * 100
                                    ).toFixed(0)}
                                    %)
                                  </td>
                                  <td>
                                    <span className={`cat-badge ${catClass}`}>
                                      {r.majority_vote_category_label}
                                    </span>
                                  </td>
                                  <td>
                                    <strong>{r.best_model_name}</strong> (
                                    <span
                                      className={
                                        r.best_model_return >= 0
                                          ? "dir-up"
                                          : "dir-down"
                                      }
                                    >
                                      {r.best_model_return_pct}
                                    </span>
                                    )
                                  </td>
                                  <td onClick={(e) => e.stopPropagation()}>
                                    <button
                                      type="button"
                                      className="btn btn-secondary btn-sm"
                                      style={{ marginRight: "0.28rem" }}
                                      onClick={() => {
                                        setActiveStockId(r.stock_id);
                                        setTableViewMode("methods");
                                      }}
                                    >
                                      Methods
                                    </button>
                                    <button
                                      type="button"
                                      className="btn btn-primary btn-sm"
                                      onClick={() => {
                                        const cleanTicker =
                                          !r.ticker.startsWith("ID#")
                                            ? r.ticker
                                            : "";
                                        setTickerInput(cleanTicker);
                                        setStockIdInput(String(r.stock_id));
                                        runCompareAllMethods({
                                          horizons: selectedHorizons,
                                          thresholds: parseThresholds(),
                                          include_metrics: true,
                                          xtb_only: xtbOnly,
                                          stock_id: r.stock_id,
                                          ...(cleanTicker
                                            ? { ticker: cleanTicker }
                                            : {}),
                                        });
                                      }}
                                    >
                                      Only This
                                    </button>
                                  </td>
                                </tr>
                              );
                            })
                          )}
                        </tbody>
                      </table>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="consensus-grid">
                      <div className="stat-box">
                        <div className="stat-label">Majority Vote Category</div>
                        <div className="stat-value">
                          {consensus.majority_vote_category ? (
                            <span
                              className={`cat-badge ${getCategoryClass(
                                consensus.majority_vote_category,
                                numCategories
                              )}`}
                            >
                              {consensus.majority_vote_category_label ||
                                `Cat ${consensus.majority_vote_category}`}
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          {currentHorizonData
                            ? `${(
                                (consensus.category_agreement_ratio || 0) * 100
                              ).toFixed(0)}% agreement (${
                                currentHorizonData.methods_count
                              } methods)`
                            : "Run prediction"}
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">
                          Mean Predicted Return &amp; Price
                        </div>
                        <div className="stat-value">
                          {consensus.mean_predicted_return !== undefined ? (
                            <span
                              className={
                                consensus.mean_predicted_return >= 0
                                  ? "dir-up"
                                  : "dir-down"
                              }
                            >
                              {consensus.mean_predicted_return_pct}
                              {currentStockClose !== null
                                ? ` → ${(
                                    currentStockClose *
                                    (1.0 +
                                      Number(consensus.mean_predicted_return))
                                  ).toFixed(2)}`
                                : ""}
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          Close:{" "}
                          {currentStockClose !== null
                            ? currentStockClose.toFixed(2)
                            : "—"}{" "}
                          • Median: {consensus.median_predicted_return_pct || "—"}
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">Majority Direction</div>
                        <div className="stat-value">
                          {consensus.majority_direction ? (
                            <span
                              className={
                                consensus.majority_direction === "UP"
                                  ? "dir-up"
                                  : "dir-down"
                              }
                            >
                              {consensus.majority_direction} (
                              {(
                                (consensus.direction_agreement_ratio || 0) * 100
                              ).toFixed(0)}
                              %)
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          UP: {consensus.direction_votes?.UP || 0} | DOWN:{" "}
                          {consensus.direction_votes?.DOWN || 0}
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">Best Ranked Pick</div>
                        <div className="stat-value">
                          {consensus.best_ranked_model_pick
                            ? `${consensus.best_ranked_model_pick.model_name} (${consensus.best_ranked_model_pick.predicted_return_pct})`
                            : "—"}
                        </div>
                        <div className="stat-sub">
                          {consensus.best_ranked_model_pick
                            ? `Cat ${consensus.best_ranked_model_pick.predicted_category}: ${consensus.best_ranked_model_pick.category_label}`
                            : "—"}
                        </div>
                      </div>
                    </div>

                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "rank" ? "sorted-active" : ""
                              }`}
                              onClick={() => toggleMethodSort("rank")}
                            >
                              Rank
                              {sortArrow(methodSortCol, "rank", methodSortAsc)}
                            </th>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "model_name"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() => toggleMethodSort("model_name")}
                            >
                              Method
                              {sortArrow(
                                methodSortCol,
                                "model_name",
                                methodSortAsc
                              )}
                            </th>
                            <th>Type</th>
                            <th>Close</th>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "predicted_price"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleMethodSort("predicted_price")
                              }
                            >
                              Pred Price
                              {sortArrow(
                                methodSortCol,
                                "predicted_price",
                                methodSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "predicted_return"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleMethodSort("predicted_return")
                              }
                            >
                              Pred Return
                              {sortArrow(
                                methodSortCol,
                                "predicted_return",
                                methodSortAsc
                              )}
                            </th>
                            <th>Dir</th>
                            <th>Category</th>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "val_category_accuracy"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleMethodSort("val_category_accuracy")
                              }
                            >
                              Val Cat Acc
                              {sortArrow(
                                methodSortCol,
                                "val_category_accuracy",
                                methodSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "val_direction_accuracy"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleMethodSort("val_direction_accuracy")
                              }
                            >
                              Val Dir Acc
                              {sortArrow(
                                methodSortCol,
                                "val_direction_accuracy",
                                methodSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "val_mae"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() => toggleMethodSort("val_mae")}
                            >
                              Val MAE
                              {sortArrow(
                                methodSortCol,
                                "val_mae",
                                methodSortAsc
                              )}
                            </th>
                          </tr>
                        </thead>
                        <tbody>
                          {filteredSortedMethods.length === 0 ? (
                            <tr>
                              <td
                                colSpan={11}
                                className="muted"
                                style={{ textAlign: "center", padding: "2rem" }}
                              >
                                No methods match the current filter criteria.
                              </td>
                            </tr>
                          ) : (
                            filteredSortedMethods.map((m, idx) => {
                              const isReg = m.model_type === "regression";
                              const retClass =
                                m.predicted_return >= 0 ? "dir-up" : "dir-down";
                              const dirClass =
                                m.predicted_direction === "UP"
                                  ? "dir-up"
                                  : "dir-down";
                              const catClass = getCategoryClass(
                                m.predicted_category,
                                numCategories
                              );

                              return (
                                <tr key={m.model_key}>
                                  <td>
                                    <strong>#{m.rank || idx + 1}</strong>
                                  </td>
                                  <td>
                                    <strong>{m.model_name}</strong>
                                  </td>
                                  <td>
                                    <span
                                      className={`type-pill ${
                                        isReg ? "type-reg" : "type-clf"
                                      }`}
                                    >
                                      {isReg ? "REG" : "CLF"}
                                    </span>
                                  </td>
                                  <td>
                                    {currentStockClose !== null
                                      ? currentStockClose.toFixed(2)
                                      : "—"}
                                  </td>
                                  <td className={retClass}>
                                    <strong>
                                      {m.predicted_price !== null
                                        ? Number(m.predicted_price).toFixed(2)
                                        : "—"}
                                    </strong>
                                  </td>
                                  <td className={retClass}>
                                    {m.predicted_return_pct}
                                  </td>
                                  <td className={dirClass}>
                                    {m.predicted_direction}
                                  </td>
                                  <td>
                                    <span className={`cat-badge ${catClass}`}>
                                      {m.category_label}
                                    </span>
                                  </td>
                                  <td>{fmtPct(m.val_category_accuracy)}</td>
                                  <td>{fmtPct(m.val_direction_accuracy)}</td>
                                  <td>{fmtNum(m.val_mae)}</td>
                                </tr>
                              );
                            })
                          )}
                        </tbody>
                      </table>
                    </div>
                  </>
                )}
              </>
            ) : (
              <>
                <div className="table-toolbar">
                  <div className="table-toolbar-left">
                    <input
                      type="text"
                      className="toolbar-input"
                      placeholder="Search method..."
                      value={methodSearchQuery}
                      onChange={(e) => setMethodSearchQuery(e.target.value)}
                    />
                    <select
                      className="toolbar-select"
                      value={lbHorizonFilter}
                      onChange={(e) => setLbHorizonFilter(e.target.value)}
                    >
                      <option value="ALL">All Horizons</option>
                      {availableHorizonKeys.map((hk) => (
                        <option key={hk} value={hk}>
                          Horizon {hk}
                        </option>
                      ))}
                    </select>
                    <select
                      className="toolbar-select"
                      value={methodTypeFilter}
                      onChange={(e) => setMethodTypeFilter(e.target.value)}
                    >
                      <option value="ALL">All Types (REG + CLF)</option>
                      <option value="regression">Regressors (REG)</option>
                      <option value="classification">Classifiers (CLF)</option>
                    </select>
                  </div>
                </div>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "rank" ? "sorted-active" : ""
                          }`}
                          onClick={() => toggleLbSort("rank")}
                        >
                          Rank{sortArrow(lbSortCol, "rank", lbSortAsc)}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "model_name" ? "sorted-active" : ""
                          }`}
                          onClick={() => toggleLbSort("model_name")}
                        >
                          Method{sortArrow(lbSortCol, "model_name", lbSortAsc)}
                        </th>
                        <th>Type</th>
                        <th>Horizon</th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "selection_score"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() => toggleLbSort("selection_score")}
                        >
                          Score
                          {sortArrow(lbSortCol, "selection_score", lbSortAsc)}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "val_category_accuracy"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() => toggleLbSort("val_category_accuracy")}
                        >
                          Val Cat Acc
                          {sortArrow(
                            lbSortCol,
                            "val_category_accuracy",
                            lbSortAsc
                          )}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "val_direction_accuracy"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() => toggleLbSort("val_direction_accuracy")}
                        >
                          Val Dir Acc
                          {sortArrow(
                            lbSortCol,
                            "val_direction_accuracy",
                            lbSortAsc
                          )}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "val_mae" ? "sorted-active" : ""
                          }`}
                          onClick={() => toggleLbSort("val_mae")}
                        >
                          Val MAE{sortArrow(lbSortCol, "val_mae", lbSortAsc)}
                        </th>
                        <th>Test Cat Acc</th>
                        <th>Test Dir Acc</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredSortedLeaderboard.length === 0 ? (
                        <tr>
                          <td
                            colSpan={10}
                            className="muted"
                            style={{ textAlign: "center", padding: "2rem" }}
                          >
                            Run &quot;Compare All 29&quot; or complete a
                            training run to view the accuracy leaderboard.
                          </td>
                        </tr>
                      ) : (
                        filteredSortedLeaderboard.map((r, i) => {
                          const isReg = r.model_type === "regression";
                          return (
                            <tr key={`${r.hKey}-${r.model_key}-${i}`}>
                              <td>
                                <strong>#{r.rank || i + 1}</strong>
                              </td>
                              <td>
                                <strong>{r.model_name}</strong>
                              </td>
                              <td>
                                <span
                                  className={`type-pill ${
                                    isReg ? "type-reg" : "type-clf"
                                  }`}
                                >
                                  {isReg ? "REG" : "CLF"}
                                </span>
                              </td>
                              <td>
                                <strong>{r.hKey}</strong>
                              </td>
                              <td>{fmtNum(r.selection_score)}</td>
                              <td>
                                <strong>
                                  {fmtPct(r.val_category_accuracy)}
                                </strong>
                              </td>
                              <td>{fmtPct(r.val_direction_accuracy)}</td>
                              <td>{fmtNum(r.val_mae)}</td>
                              <td>{fmtPct(r.test_category_accuracy)}</td>
                              <td>{fmtPct(r.test_direction_accuracy)}</td>
                            </tr>
                          );
                        })
                      )}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* ==================== PAGE 2: TRAIN, SPLITS & CATEGORIES ==================== */}
      {activePage === "train" && (
        <div className="workspace workspace-split-wide">
          {/* Left: Category Thresholds Config */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">Return Category Thresholds</div>
            </div>
            <div className="panel-scroll">
              <div className="control-section">
                <div className="control-section-header">
                  <span>Category Bin Boundaries</span>
                </div>
                <div className="form-group">
                  <label>Thresholds (Comma-separated % or Decimals)</label>
                  <input
                    type="text"
                    value={thresholdsInput}
                    onChange={(e) => {
                      setThresholdsInput(e.target.value);
                      setCustomCategoriesMap(undefined);
                    }}
                  />
                  <p className="muted" style={{ marginTop: "0.25rem" }}>
                    Decimals (<code>-0.05, -0.02, 0.02, 0.05</code>) or % (
                    <code>-5, -2, 2, 5</code>).
                  </p>
                </div>

                <div className="category-pills">
                  {categoryBins.map((b) => (
                    <div key={b.id} className={`cat-badge ${b.cls}`}>
                      <span>Category {b.id}</span>
                      <span>{b.label}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="panel-footer-sticky">
              <div className="btn-group">
                <button
                  className="btn btn-secondary"
                  onClick={() => setCustomCategoriesMap(undefined)}
                >
                  Preview Bins
                </button>
                <button
                  className="btn btn-primary"
                  onClick={saveThresholdsViaMqtt}
                >
                  Save via MQTT
                </button>
              </div>
            </div>
          </div>

          {/* Right: Dataframe & Date Split Selection */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                Train &amp; Test Dataframe Selection
              </div>
              <button className="btn btn-purple" onClick={triggerTraining}>
                ▶ Train All 29 Models on Selected Dataframe
              </button>
            </div>

            <div className="panel-scroll">
              {renderXtbToggleBox()}

              <div className="control-section">
                <div className="control-section-header">
                  <span>Dataset Source &amp; Rolling Window</span>
                </div>
                <div className="row-2">
                  <div className="form-group">
                    <label>Select Dataframe / Dataset Source</label>
                    <select
                      value={datasetSource}
                      onChange={(e) => setDatasetSource(e.target.value)}
                    >
                      {availableDataframes.map((df) => (
                        <option key={df.key} value={df.key}>
                          {df.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="form-group">
                    <label>Walk-Forward Training Window</label>
                    <select
                      value={trainingYears}
                      onChange={(e) => setTrainingYears(e.target.value)}
                    >
                      <option value="1">1 Year Rolling Window</option>
                      <option value="2">2 Years Rolling Window</option>
                      <option value="3">
                        3 Years Rolling Window (Default)
                      </option>
                      <option value="5">5 Years Rolling Window</option>
                      <option value="0">All Available Historical Years</option>
                    </select>
                  </div>
                </div>

                {datasetSource === "database_subset" && (
                  <div className="row-2">
                    <div className="form-group">
                      <label>Max Stocks Limit (Empty = ALL)</label>
                      <input
                        type="number"
                        placeholder="e.g. 200"
                        value={maxStocksTrain}
                        onChange={(e) => setMaxStocksTrain(e.target.value)}
                      />
                    </div>
                    <div className="form-group">
                      <label>Or Specific Tickers (Comma-separated)</label>
                      <input
                        type="text"
                        placeholder="e.g. AAPL, CDR.WA, PKO.WA"
                        value={trainTickersFilter}
                        onChange={(e) => setTrainTickersFilter(e.target.value)}
                      />
                    </div>
                  </div>
                )}

                <div className="checkbox-group" style={{ marginTop: "0.3rem" }}>
                  <label className="chip-label">
                    <input
                      type="checkbox"
                      checked={useCustomDateSplits}
                      onChange={(e) => setUseCustomDateSplits(e.target.checked)}
                    />{" "}
                    Customize Train / Validation / Test Date Splits
                  </label>
                  <label className="chip-label">
                    <input
                      type="checkbox"
                      checked={tuneHyperparams}
                      onChange={(e) => setTuneHyperparams(e.target.checked)}
                    />{" "}
                    Tune Hyperparameters
                  </label>
                  <label className="chip-label">
                    <input
                      type="checkbox"
                      checked={waitForTrainCompletion}
                      onChange={(e) =>
                        setWaitForTrainCompletion(e.target.checked)
                      }
                    />{" "}
                    Wait for Full Leaderboard Reply
                  </label>
                </div>
              </div>

              {useCustomDateSplits && (
                <div className="row-3">
                  <div className="control-section" style={{ marginBottom: 0 }}>
                    <div className="control-section-header">
                      <span>Training Split</span>
                    </div>
                    <div className="form-group">
                      <label>Start Date</label>
                      <input
                        type="date"
                        value={trainStartDate}
                        onChange={(e) => setTrainStartDate(e.target.value)}
                      />
                    </div>
                    <div className="form-group">
                      <label>End Date</label>
                      <input
                        type="date"
                        value={trainEndDate}
                        onChange={(e) => setTrainEndDate(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="control-section" style={{ marginBottom: 0 }}>
                    <div className="control-section-header">
                      <span>Validation Split</span>
                    </div>
                    <div className="form-group">
                      <label>Start Date</label>
                      <input
                        type="date"
                        value={valStartDate}
                        onChange={(e) => setValStartDate(e.target.value)}
                      />
                    </div>
                    <div className="form-group">
                      <label>End Date</label>
                      <input
                        type="date"
                        value={valEndDate}
                        onChange={(e) => setValEndDate(e.target.value)}
                      />
                    </div>
                  </div>

                  <div className="control-section" style={{ marginBottom: 0 }}>
                    <div className="control-section-header">
                      <span>Held-Out Test Split</span>
                    </div>
                    <div className="form-group">
                      <label>Start Date</label>
                      <input
                        type="date"
                        value={testStartDate}
                        onChange={(e) => setTestStartDate(e.target.value)}
                      />
                    </div>
                    <div className="form-group">
                      <label>End Date</label>
                      <input
                        type="date"
                        value={testEndDate}
                        onChange={(e) => setTestEndDate(e.target.value)}
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ==================== PAGE 3: TRADING & TAX SIMULATOR ==================== */}
      {activePage === "simulate" && (
        <div className="workspace workspace-split-wide">
          {/* Left Panel: Clean Grouped Controls + Sticky Action Footer */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                Trading &amp; Tax Simulator Setup
              </div>
            </div>
            <div className="panel-scroll">
              {renderXtbToggleBox(true)}

              {/* Section 1: Target Universe, Capital, Horizon & Sim Days */}
              <div className="control-section">
                <div className="control-section-header">
                  <span>1. Universe, Capital &amp; Window</span>
                  {(simTickerInput || simStockIdInput) && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      style={{ padding: "0.08rem 0.38rem", fontSize: "0.66rem" }}
                      onClick={() => {
                        setSimTickerInput("");
                        setSimStockIdInput("");
                      }}
                    >
                      ✕ Clear (All)
                    </button>
                  )}
                </div>

                <div className="row-2" style={{ marginBottom: "0.45rem" }}>
                  <div>
                    <label>Ticker (Empty = Portfolio)</label>
                    <input
                      type="text"
                      list="tickerList"
                      placeholder={
                        xtbOnly ? "All XTB (or AAPL)" : "All DB (or AAPL)"
                      }
                      value={simTickerInput}
                      onChange={(e) => {
                        const val = e.target.value;
                        setSimTickerInput(val);
                        const found = availableStocksMeta.find(
                          (s) =>
                            s.ticker.toLowerCase() === val.trim().toLowerCase()
                        );
                        setSimStockIdInput(found ? String(found.stock_id) : "");
                      }}
                    />
                  </div>
                  <div>
                    <label>Max Stocks Limit</label>
                    <input
                      type="number"
                      placeholder="Empty = ALL"
                      value={simMaxStocks}
                      onChange={(e) => setSimMaxStocks(e.target.value)}
                    />
                  </div>
                </div>

                <div className="row-3">
                  <div>
                    <label>Initial Capital</label>
                    <input
                      type="number"
                      value={simInitialCapital}
                      onChange={(e) => setSimInitialCapital(e.target.value)}
                    />
                  </div>
                  <div>
                    <label>Sim Days</label>
                    <input
                      type="number"
                      value={simDays}
                      onChange={(e) => setSimDays(e.target.value)}
                      title="Number of historical trading days to simulate day-by-day"
                    />
                  </div>
                  <div>
                    <label>Hold Step</label>
                    <select
                      value={simHorizon}
                      onChange={(e) =>
                        setSimHorizon(parseInt(e.target.value, 10))
                      }
                    >
                      {[1, 2, 3, 5, 7, 10].map((h) => (
                        <option key={h} value={h}>
                          {h}d Hold
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>

              {/* Section 2: Diversification & Position Sizing Strategy */}
              <div className="control-section">
                <div className="control-section-header">
                  <span>2. Diversification &amp; Position Sizing</span>
                </div>
                <div className="row-2" style={{ marginBottom: "0.45rem" }}>
                  <div>
                    <label>Sizing Mode</label>
                    <select
                      value={simAllocationMode}
                      onChange={(e) =>
                        setSimAllocationMode(
                          e.target.value as
                            | "equal"
                            | "weighted"
                            | "inverse_volatility"
                        )
                      }
                    >
                      <option value="weighted">Return-Weighted</option>
                      <option value="equal">Equal-Weight</option>
                      <option value="inverse_volatility">
                        Inverse Volatility
                      </option>
                    </select>
                  </div>
                  <div>
                    <label>Horizon Signal</label>
                    <select
                      value={simRankingHorizon}
                      onChange={(e) =>
                        setSimRankingHorizon(
                          e.target.value as "combined_1d_2d" | "2d" | "1d"
                        )
                      }
                    >
                      <option value="combined_1d_2d">
                        Combined 1d + 2d
                      </option>
                      <option value="2d">2-Day Signal (2d)</option>
                      <option value="1d">1-Day Signal (1d)</option>
                    </select>
                  </div>
                </div>

                <div className="row-3" style={{ marginBottom: "0.45rem" }}>
                  <div>
                    <label>Top-K Picks</label>
                    <input
                      type="number"
                      min="1"
                      max="25"
                      value={simTopK}
                      onChange={(e) => setSimTopK(e.target.value)}
                    />
                  </div>
                  <div>
                    <label>Max % / Stock</label>
                    <input
                      type="number"
                      min="5"
                      max="100"
                      step="5"
                      value={simMaxAllocationPct}
                      onChange={(e) => setSimMaxAllocationPct(e.target.value)}
                    />
                  </div>
                  <div>
                    <label>Portfolio Mode</label>
                    <select
                      value={simMode}
                      onChange={(e) =>
                        setSimMode(e.target.value as "portfolio" | "per_stock")
                      }
                    >
                      <option value="portfolio">Top-K Portfolio</option>
                      <option value="per_stock">All Qualifying</option>
                    </select>
                  </div>
                </div>

                <div className="checkbox-group">
                  <label
                    className="chip-label"
                    style={
                      simAllowShort
                        ? {
                            borderColor: "rgba(249, 115, 22, 0.5)",
                            background: "rgba(249, 115, 22, 0.12)",
                            color: "#fdba74",
                          }
                        : {}
                    }
                    title="When enabled, bearish predictions (negative expected return & low category) open SHORT positions that profit when the stock price drops"
                  >
                    <input
                      type="checkbox"
                      checked={simAllowShort}
                      onChange={(e) => setSimAllowShort(e.target.checked)}
                    />
                    <span>
                      <strong>Allow Short Selling (LONG + SHORT)</strong>
                    </span>
                  </label>
                  <label className="chip-label">
                    <input
                      type="checkbox"
                      checked={simRoundWholeShares}
                      onChange={(e) =>
                        setSimRoundWholeShares(e.target.checked)
                      }
                    />
                    <span>Whole Shares Only</span>
                  </label>
                  <label className="chip-label">
                    <input
                      type="checkbox"
                      checked={simFilterUnprofitable}
                      onChange={(e) =>
                        setSimFilterUnprofitable(e.target.checked)
                      }
                    />
                    <span>Skip Trades Below Fees</span>
                  </label>
                </div>
              </div>

              {/* Section 3: Tax Presets & Collapsible Fine-Tuning */}
              <div className="control-section">
                <div className="control-section-header">
                  <span>3. Tax &amp; Broker Fee Preset</span>
                </div>
                <div className="preset-grid">
                  <button
                    type="button"
                    className={`preset-btn ${
                      simPreset === "gpw_standard" ? "active" : ""
                    }`}
                    onClick={() => applyTaxPreset("gpw_standard")}
                  >
                    🇵🇱 GPW (19% Tax + 0.19%)
                  </button>
                  <button
                    type="button"
                    className={`preset-btn ${
                      simPreset === "zero_commission" ? "active" : ""
                    }`}
                    onClick={() => applyTaxPreset("zero_commission")}
                  >
                    ⚡ XTB 0% Fee (19% Tax)
                  </button>
                  <button
                    type="button"
                    className={`preset-btn ${
                      simPreset === "ike_ikze_tax_free" ? "active" : ""
                    }`}
                    onClick={() => applyTaxPreset("ike_ikze_tax_free")}
                  >
                    🛡 IKE/IKZE (0% Tax)
                  </button>
                  <button
                    type="button"
                    className={`preset-btn ${
                      simPreset === "foreign_fx_broker" ? "active" : ""
                    }`}
                    onClick={() => applyTaxPreset("foreign_fx_broker")}
                  >
                    🌍 Foreign + 0.5% FX
                  </button>
                </div>
                <button
                  type="button"
                  className={`preset-btn ${
                    simPreset === "zero_friction" ? "active" : ""
                  }`}
                  style={{
                    width: "100%",
                    textAlign: "center",
                    marginBottom: "0.45rem",
                  }}
                  onClick={() => applyTaxPreset("zero_friction")}
                >
                  🔬 Zero Friction Baseline (0% Tax / 0% Fees / 0% Slippage)
                </button>

                <div
                  className={`control-section-header clickable ${
                    simShowTaxDetails ? "open" : ""
                  }`}
                  onClick={() => setSimShowTaxDetails((p) => !p)}
                  style={{ marginTop: "0.25rem" }}
                >
                  <span>Custom Tax, Fees &amp; Stop-Loss / Take-Profit</span>
                  <span>{simShowTaxDetails ? "▾ Hide" : "▸ Expand"}</span>
                </div>

                {simShowTaxDetails && (
                  <>
                    <div className="row-2" style={{ marginBottom: "0.45rem" }}>
                      <div>
                        <label>Min Return %</label>
                        <input
                          type="number"
                          step="0.1"
                          value={simMinReturnPct}
                          onChange={(e) => setSimMinReturnPct(e.target.value)}
                        />
                      </div>
                      <div>
                        <label>Min Category</label>
                        <select
                          value={simMinCategory}
                          onChange={(e) => setSimMinCategory(e.target.value)}
                        >
                          {categoryBins.map((b) => (
                            <option key={b.id} value={String(b.id)}>
                              Cat ≥ {b.id}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="row-2" style={{ marginBottom: "0.45rem" }}>
                      <div>
                        <label>Stop-Loss % (Opt)</label>
                        <input
                          type="number"
                          step="0.5"
                          placeholder="None"
                          value={simStopLossPct}
                          onChange={(e) => setSimStopLossPct(e.target.value)}
                        />
                      </div>
                      <div>
                        <label>Take-Profit % (Opt)</label>
                        <input
                          type="number"
                          step="0.5"
                          placeholder="None"
                          value={simTakeProfitPct}
                          onChange={(e) => setSimTakeProfitPct(e.target.value)}
                        />
                      </div>
                    </div>

                    <div className="row-2" style={{ marginBottom: "0.45rem" }}>
                      <div>
                        <label>Capital Gains Tax %</label>
                        <input
                          type="number"
                          step="0.5"
                          value={simTaxRatePct}
                          onChange={(e) => {
                            setSimTaxRatePct(e.target.value);
                            setSimPreset("custom");
                          }}
                        />
                      </div>
                      <div>
                        <label>Tax Mode</label>
                        <select
                          value={simTaxMode}
                          onChange={(e) => {
                            setSimTaxMode(
                              e.target.value as
                                | "loss_offset"
                                | "per_trade"
                                | "end_of_simulation"
                            );
                            setSimPreset("custom");
                          }}
                        >
                          <option value="loss_offset">
                            Loss Offset Shield
                          </option>
                          <option value="per_trade">Per Trade</option>
                          <option value="end_of_simulation">
                            End of Period
                          </option>
                        </select>
                      </div>
                    </div>

                    <div className="row-2">
                      <div>
                        <label>Broker Fee % / Min</label>
                        <div className="row-2">
                          <input
                            type="number"
                            step="0.01"
                            value={simCommissionPct}
                            onChange={(e) => {
                              setSimCommissionPct(e.target.value);
                              setSimPreset("custom");
                            }}
                          />
                          <input
                            type="number"
                            step="0.5"
                            value={simMinCommission}
                            onChange={(e) => {
                              setSimMinCommission(e.target.value);
                              setSimPreset("custom");
                            }}
                          />
                        </div>
                      </div>
                      <div>
                        <label>Slippage % / FX %</label>
                        <div className="row-2">
                          <input
                            type="number"
                            step="0.01"
                            value={simSlippagePct}
                            onChange={(e) => {
                              setSimSlippagePct(e.target.value);
                              setSimPreset("custom");
                            }}
                          />
                          <input
                            type="number"
                            step="0.05"
                            value={simFxFeePct}
                            onChange={(e) => {
                              setSimFxFeePct(e.target.value);
                              setSimPreset("custom");
                            }}
                          />
                        </div>
                      </div>
                    </div>
                  </>
                )}
              </div>

              {/* Section 4: Prediction Method Selector */}
              <div className="control-section" style={{ marginBottom: 0 }}>
                <div className="control-section-header">
                  <span>4. Method to Simulate</span>
                </div>
                <select
                  value={simModel}
                  onChange={(e) => setSimModel(e.target.value)}
                >
                  {renderGroupedModelOptions(
                    "★ Simulate & Compare ALL 29 Methods + Buy & Hold"
                  )}
                </select>
              </div>
            </div>

            {/* Sticky Footer Action Buttons */}
            <div className="panel-footer-sticky">
              <div className="btn-group">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => runTradingSimulation(false)}
                >
                  ▶ Simulate Selected
                </button>
                <button
                  type="button"
                  className="btn btn-purple"
                  onClick={() => runTradingSimulation(true)}
                >
                  ★ Compare All 29 + B&amp;H
                </button>
              </div>
            </div>
          </div>

          {/* Right Panel: Simulation Results, Equity Curve Chart & Interactive Tables */}
          <div className="panel">
            <div className="panel-header">
              <div className="sub-tabs">
                <button
                  type="button"
                  className={`sub-tab-btn ${
                    simSubTab === "daily" ? "active" : ""
                  }`}
                  onClick={() => setSimSubTab("daily")}
                >
                  Daily Progression ({activeSimCurve.length} Days)
                </button>
                <button
                  type="button"
                  className={`sub-tab-btn ${
                    simSubTab === "leaderboard" ? "active" : ""
                  }`}
                  onClick={() => setSimSubTab("leaderboard")}
                >
                  Method Leaderboard ({simLeaderboardAll.length})
                </button>
                <button
                  type="button"
                  className={`sub-tab-btn ${
                    simSubTab === "tickers" ? "active" : ""
                  }`}
                  onClick={() => setSimSubTab("tickers")}
                >
                  Per-Ticker Breakdown ({activeSimTickers.length})
                </button>
                <button
                  type="button"
                  className={`sub-tab-btn ${
                    simSubTab === "trades" ? "active" : ""
                  }`}
                  onClick={() => setSimSubTab("trades")}
                >
                  Trade Ledger ({activeSimTrades.length})
                </button>
              </div>

              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "0.4rem",
                  flexWrap: "wrap",
                }}
              >
                {simLeaderboardAll.length > 0 && (
                  <select
                    className="toolbar-select"
                    value={activeSimSummary?.model_key || simActiveMethodKey}
                    onChange={(e) => setSimActiveMethodKey(e.target.value)}
                  >
                    {simLeaderboardAll.map((item) => (
                      <option key={item.model_key} value={item.model_key}>
                        #{item.rank} {item.model_name} (Net:{" "}
                        {item.net_return_pct >= 0 ? "+" : ""}
                        {item.net_return_pct}%)
                      </option>
                    ))}
                  </select>
                )}
                <input
                  type="text"
                  className="toolbar-input"
                  placeholder="Filter table..."
                  value={simSearchQuery}
                  onChange={(e) => setSimSearchQuery(e.target.value)}
                />
                {simChartPaths && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setSimShowChart((p) => !p)}
                  >
                    {simShowChart ? "Hide Chart" : "Show Chart"}
                  </button>
                )}
              </div>
            </div>

            {/* 1. Top Summary Stat Cards for Active Method */}
            <div className="consensus-grid">
              <div className="stat-box">
                <div className="stat-label">
                  Net Final ({activeSimSummary?.model_name || "—"})
                </div>
                <div className="stat-value">
                  {activeSimSummary ? (
                    <span
                      className={
                        activeSimSummary.net_profit >= 0 ? "dir-up" : "dir-down"
                      }
                    >
                      {fmtMoney(activeSimSummary.net_final_capital)} (
                      {activeSimSummary.net_return_pct >= 0 ? "+" : ""}
                      {activeSimSummary.net_return_pct}%)
                    </span>
                  ) : (
                    "—"
                  )}
                </div>
                <div className="stat-sub">
                  Initial:{" "}
                  {fmtMoney(simResponse?.initial_capital || simInitialCapital)}{" "}
                  • Net P&amp;L:{" "}
                  {activeSimSummary
                    ? `${activeSimSummary.net_profit >= 0 ? "+" : ""}${fmtMoney(
                        activeSimSummary.net_profit
                      )}`
                    : "—"}
                </div>
              </div>

              <div className="stat-box">
                <div className="stat-label">Gross Final (Before Tax/Fees)</div>
                <div className="stat-value">
                  {activeSimSummary ? (
                    <span
                      className={
                        activeSimSummary.gross_profit >= 0
                          ? "dir-up"
                          : "dir-down"
                      }
                    >
                      {fmtMoney(activeSimSummary.gross_final_capital)} (
                      {activeSimSummary.gross_return_pct >= 0 ? "+" : ""}
                      {activeSimSummary.gross_return_pct}%)
                    </span>
                  ) : (
                    "—"
                  )}
                </div>
                <div className="stat-sub">
                  Gross P&amp;L:{" "}
                  {activeSimSummary
                    ? `${
                        activeSimSummary.gross_profit >= 0 ? "+" : ""
                      }${fmtMoney(activeSimSummary.gross_profit)}`
                    : "—"}{" "}
                  • Drag: {activeSimSummary?.tax_drag_pct ?? 0}%
                </div>
              </div>

              <div className="stat-box">
                <div className="stat-label">Total Taxes &amp; Broker Fees</div>
                <div className="stat-value" style={{ color: "#fca5a5" }}>
                  {activeSimSummary
                    ? `-${fmtMoney(activeSimSummary.total_deductions)}`
                    : "—"}
                </div>
                <div className="stat-sub">
                  Tax: {fmtMoney(activeSimSummary?.total_tax_paid || 0)} • Fee:{" "}
                  {fmtMoney(activeSimSummary?.total_commissions_paid || 0)} •
                  Slip: {fmtMoney(activeSimSummary?.total_slippage_cost || 0)}
                </div>
              </div>

              <div className="stat-box">
                <div className="stat-label">Win Rate, Drawdown &amp; Sharpe</div>
                <div className="stat-value">
                  {activeSimSummary
                    ? `${activeSimSummary.win_rate_pct} (${activeSimSummary.total_trades} trades)`
                    : "—"}
                </div>
                <div className="stat-sub">
                  Max DD: -{activeSimSummary?.max_drawdown_pct ?? 0}% • Sharpe:{" "}
                  {activeSimSummary?.sharpe_ratio ?? "—"}
                </div>
              </div>
            </div>

            {/* 2. Interactive Gross vs. Net Equity Curve Chart */}
            {simChartPaths && simShowChart && (
              <div className="equity-chart-box">
                <div className="equity-chart-header">
                  <div>
                    <strong>
                      Equity Curve: {activeSimSummary?.model_name}
                    </strong>{" "}
                    <span className="muted">
                      ({simChartPaths.startDate} → {simChartPaths.endDate} •{" "}
                      {activeSimCurve.length} Days • Range:{" "}
                      {fmtMoney(simChartPaths.minV)} ..{" "}
                      {fmtMoney(simChartPaths.maxV)})
                    </span>
                    {simResponse?.is_partial && (
                      <span
                        style={{
                          marginLeft: "0.5rem",
                          padding: "0.1rem 0.42rem",
                          borderRadius: "4px",
                          background: "rgba(34, 197, 94, 0.18)",
                          color: "#4ade80",
                          fontSize: "0.71rem",
                          fontWeight: 700,
                        }}
                      >
                        ⚡ LIVE DAY {simResponse.trading_sessions} /{" "}
                        {simResponse.total_trading_sessions ||
                          simResponse.trading_sessions}{" "}
                        ({simChartPaths.endDate})
                      </span>
                    )}
                  </div>
                  <div className="equity-legend">
                    <span className="legend-item">
                      <span
                        className="legend-swatch"
                        style={{ background: "#38bdf8" }}
                      />
                      Gross Equity
                    </span>
                    <span className="legend-item">
                      <span
                        className="legend-swatch"
                        style={{ background: "#22c55e" }}
                      />
                      <strong>Net Equity (After Tax &amp; Fees)</strong>
                    </span>
                    <span className="legend-item">
                      <span
                        className="legend-swatch"
                        style={{ background: "#94a3b8" }}
                      />
                      Buy &amp; Hold Benchmark
                    </span>
                  </div>
                </div>
                <svg
                  viewBox={`0 0 ${simChartPaths.W} ${simChartPaths.H}`}
                  style={{ width: "100%", height: "96px", display: "block" }}
                >
                  <polyline
                    fill="none"
                    stroke="#64748b"
                    strokeWidth="1.5"
                    strokeDasharray="4 3"
                    points={simChartPaths.benchPoints}
                  />
                  <polyline
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth="1.8"
                    points={simChartPaths.grossPoints}
                  />
                  <polyline
                    fill="none"
                    stroke="#22c55e"
                    strokeWidth="2.4"
                    points={simChartPaths.netPoints}
                  />
                </svg>
              </div>
            )}

            {/* 2.5 Sub-Tab 0: Day-by-Day Equity Progression */}
            {simSubTab === "daily" && (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Day #</th>
                      <th>Date</th>
                      <th>Net Equity (After Tax &amp; Fees)</th>
                      <th>Daily Net Change</th>
                      <th>Net ROI %</th>
                      <th>Gross Equity</th>
                      <th>Buy &amp; Hold Benchmark</th>
                      <th>Cum. Tax Paid</th>
                      <th>Cum. Broker Fees</th>
                      <th>Drawdown %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeSimCurve.length === 0 ? (
                      <tr>
                        <td
                          colSpan={10}
                          className="muted"
                          style={{
                            textAlign: "center",
                            padding: "2rem",
                            whiteSpace: "normal",
                          }}
                        >
                          Click &quot;Simulate Selected&quot; or &quot;Compare
                          All 29 + B&amp;H&quot; on the left to watch the equity
                          curve and day-by-day progression generate live for
                          every simulated day.
                        </td>
                      </tr>
                    ) : (
                      activeSimCurve
                        .filter((pt) => {
                          if (!simSearchQuery.trim()) return true;
                          return String(pt.date)
                            .toLowerCase()
                            .includes(simSearchQuery.trim().toLowerCase());
                        })
                        .map((pt, idx) => {
                          const initCap = Number(
                            simResponse?.initial_capital ||
                              simInitialCapital ||
                              10000
                          );
                          const netEq = Number(pt.net_equity ?? initCap);
                          const grossEq = Number(pt.gross_equity ?? initCap);
                          const benchEq = Number(
                            pt.benchmark_equity ?? initCap
                          );
                          const prevNet =
                            idx > 0
                              ? Number(
                                  activeSimCurve[idx - 1]?.net_equity ?? initCap
                                )
                              : initCap;
                          const dailyDiff = netEq - prevNet;
                          const dailyDiffPct =
                            prevNet > 0 ? (dailyDiff / prevNet) * 100.0 : 0.0;
                          const totalNetRoi =
                            initCap > 0
                              ? ((netEq - initCap) / initCap) * 100.0
                              : 0.0;
                          return (
                            <tr key={`${pt.date}-${idx}`}>
                              <td>
                                <strong>Day {idx + 1}</strong>
                              </td>
                              <td>
                                <strong>{pt.date}</strong>
                              </td>
                              <td
                                className={
                                  netEq >= initCap ? "dir-up" : "dir-down"
                                }
                              >
                                <strong>{fmtMoney(netEq)}</strong>
                              </td>
                              <td
                                className={
                                  dailyDiff >= 0 ? "dir-up" : "dir-down"
                                }
                              >
                                {dailyDiff >= 0 ? "+" : ""}
                                {fmtMoney(dailyDiff)} (
                                {dailyDiffPct >= 0 ? "+" : ""}
                                {dailyDiffPct.toFixed(2)}%)
                              </td>
                              <td
                                className={
                                  totalNetRoi >= 0 ? "dir-up" : "dir-down"
                                }
                              >
                                <strong>
                                  {totalNetRoi >= 0 ? "+" : ""}
                                  {totalNetRoi.toFixed(2)}%
                                </strong>
                              </td>
                              <td>{fmtMoney(grossEq)}</td>
                              <td className="muted">{fmtMoney(benchEq)}</td>
                              <td>{fmtMoney(pt.cumulative_tax ?? 0)}</td>
                              <td>{fmtMoney(pt.cumulative_fees ?? 0)}</td>
                              <td style={{ color: "#fca5a5" }}>
                                -{Number(pt.drawdown_pct ?? 0).toFixed(2)}%
                              </td>
                            </tr>
                          );
                        })
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {/* 3. Sub-Tab A: Method Comparison Leaderboard */}
            {simSubTab === "leaderboard" && (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "rank" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimLbSort("rank")}
                      >
                        Rank{sortArrow(simLbSortCol, "rank", simLbSortAsc)}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "model_name" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimLbSort("model_name")}
                      >
                        Method
                        {sortArrow(simLbSortCol, "model_name", simLbSortAsc)}
                      </th>
                      <th>Type</th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "net_final_capital"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimLbSort("net_final_capital")}
                      >
                        Net Final Capital
                        {sortArrow(
                          simLbSortCol,
                          "net_final_capital",
                          simLbSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "net_return_pct"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimLbSort("net_return_pct")}
                      >
                        Net ROI %
                        {sortArrow(
                          simLbSortCol,
                          "net_return_pct",
                          simLbSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "gross_return_pct"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimLbSort("gross_return_pct")}
                      >
                        Gross ROI %
                        {sortArrow(
                          simLbSortCol,
                          "gross_return_pct",
                          simLbSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "total_tax_paid"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimLbSort("total_tax_paid")}
                      >
                        Taxes Paid
                        {sortArrow(
                          simLbSortCol,
                          "total_tax_paid",
                          simLbSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "total_commissions_paid"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() =>
                          toggleSimLbSort("total_commissions_paid")
                        }
                      >
                        Broker Fees
                        {sortArrow(
                          simLbSortCol,
                          "total_commissions_paid",
                          simLbSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "total_deductions"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimLbSort("total_deductions")}
                      >
                        Total Deductions
                        {sortArrow(
                          simLbSortCol,
                          "total_deductions",
                          simLbSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "total_trades" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimLbSort("total_trades")}
                      >
                        Trades
                        {sortArrow(simLbSortCol, "total_trades", simLbSortAsc)}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "win_rate" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimLbSort("win_rate")}
                      >
                        Win Rate
                        {sortArrow(simLbSortCol, "win_rate", simLbSortAsc)}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "max_drawdown_pct"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimLbSort("max_drawdown_pct")}
                      >
                        Max DD
                        {sortArrow(
                          simLbSortCol,
                          "max_drawdown_pct",
                          simLbSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simLbSortCol === "sharpe_ratio" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimLbSort("sharpe_ratio")}
                      >
                        Sharpe
                        {sortArrow(simLbSortCol, "sharpe_ratio", simLbSortAsc)}
                      </th>
                      <th>Inspect</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedSimLeaderboard.length === 0 ? (
                      <tr>
                        <td
                          colSpan={14}
                          className="muted"
                          style={{ textAlign: "center", padding: "2rem" }}
                        >
                          Run a simulation on the left to compare methods.
                        </td>
                      </tr>
                    ) : (
                      sortedSimLeaderboard.map((r) => {
                        const isSelected =
                          r.model_key ===
                          (activeSimSummary?.model_key || simActiveMethodKey);
                        const netCls =
                          r.net_return_pct >= 0 ? "dir-up" : "dir-down";
                        const grossCls =
                          r.gross_return_pct >= 0 ? "dir-up" : "dir-down";
                        return (
                          <tr
                            key={r.model_key}
                            className={`clickable-row ${
                              isSelected ? "selected-row" : ""
                            }`}
                            onClick={() => setSimActiveMethodKey(r.model_key)}
                          >
                            <td>
                              <strong>#{r.rank}</strong>
                            </td>
                            <td>
                              <strong>{r.model_name}</strong>
                            </td>
                            <td>
                              <span
                                className={`type-pill ${
                                  r.model_type === "regression"
                                    ? "type-reg"
                                    : "type-clf"
                                }`}
                              >
                                {r.model_type === "regression"
                                  ? "REG"
                                  : r.model_type === "classification"
                                  ? "CLF"
                                  : "B&H"}
                              </span>
                            </td>
                            <td className={netCls}>
                              <strong>{fmtMoney(r.net_final_capital)}</strong>
                            </td>
                            <td className={netCls}>
                              <strong>
                                {r.net_return_pct >= 0 ? "+" : ""}
                                {r.net_return_pct}%
                              </strong>
                            </td>
                            <td className={grossCls}>
                              {r.gross_return_pct >= 0 ? "+" : ""}
                              {r.gross_return_pct}%
                            </td>
                            <td>{fmtMoney(r.total_tax_paid)}</td>
                            <td>{fmtMoney(r.total_commissions_paid)}</td>
                            <td style={{ color: "#fca5a5" }}>
                              -{fmtMoney(r.total_deductions)}
                            </td>
                            <td>{r.total_trades}</td>
                            <td>{r.win_rate_pct}</td>
                            <td>-{r.max_drawdown_pct}%</td>
                            <td>{r.sharpe_ratio}</td>
                            <td onClick={(e) => e.stopPropagation()}>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                onClick={() => {
                                  setSimActiveMethodKey(r.model_key);
                                  setSimSubTab("trades");
                                }}
                              >
                                Trades ({r.total_trades})
                              </button>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {/* 4. Sub-Tab B: Per-Ticker Performance Breakdown */}
            {simSubTab === "tickers" && (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "ticker" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTickerSort("ticker")}
                      >
                        Ticker
                        {sortArrow(
                          simTickerSortCol,
                          "ticker",
                          simTickerSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "trades_count"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimTickerSort("trades_count")}
                      >
                        Trades
                        {sortArrow(
                          simTickerSortCol,
                          "trades_count",
                          simTickerSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "win_rate" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTickerSort("win_rate")}
                      >
                        Win Rate
                        {sortArrow(
                          simTickerSortCol,
                          "win_rate",
                          simTickerSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "gross_pnl"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimTickerSort("gross_pnl")}
                      >
                        Gross P&amp;L
                        {sortArrow(
                          simTickerSortCol,
                          "gross_pnl",
                          simTickerSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "tax_paid" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTickerSort("tax_paid")}
                      >
                        Tax Paid
                        {sortArrow(
                          simTickerSortCol,
                          "tax_paid",
                          simTickerSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "commissions_paid"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimTickerSort("commissions_paid")}
                      >
                        Broker Fees
                        {sortArrow(
                          simTickerSortCol,
                          "commissions_paid",
                          simTickerSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "total_deductions"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimTickerSort("total_deductions")}
                      >
                        Total Deductions
                        {sortArrow(
                          simTickerSortCol,
                          "total_deductions",
                          simTickerSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTickerSortCol === "net_pnl" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTickerSort("net_pnl")}
                      >
                        Net P&amp;L
                        {sortArrow(
                          simTickerSortCol,
                          "net_pnl",
                          simTickerSortAsc
                        )}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedSimTickers.length === 0 ? (
                      <tr>
                        <td
                          colSpan={8}
                          className="muted"
                          style={{ textAlign: "center", padding: "2rem" }}
                        >
                          No trades executed for this method under the active
                          entry criteria.
                        </td>
                      </tr>
                    ) : (
                      sortedSimTickers.map((t) => {
                        const netCls = t.net_pnl >= 0 ? "dir-up" : "dir-down";
                        const grossCls =
                          t.gross_pnl >= 0 ? "dir-up" : "dir-down";
                        return (
                          <tr key={t.stock_id}>
                            <td>
                              <strong>{t.ticker}</strong>{" "}
                              <span className="muted">(#{t.stock_id})</span>
                            </td>
                            <td>
                              {t.trades_count} ({t.winning_trades}W /{" "}
                              {t.losing_trades}L)
                            </td>
                            <td>{t.win_rate_pct}</td>
                            <td className={grossCls}>
                              {t.gross_pnl >= 0 ? "+" : ""}
                              {fmtMoney(t.gross_pnl)}
                            </td>
                            <td>{fmtMoney(t.tax_paid)}</td>
                            <td>{fmtMoney(t.commissions_paid)}</td>
                            <td style={{ color: "#fca5a5" }}>
                              -{fmtMoney(t.total_deductions)}
                            </td>
                            <td className={netCls}>
                              <strong>
                                {t.net_pnl >= 0 ? "+" : ""}
                                {fmtMoney(t.net_pnl)}
                              </strong>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {/* 5. Sub-Tab C: Chronological Trade Ledger */}
            {simSubTab === "trades" && (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th
                        className={`sortable-th ${
                          simTradeSortCol === "trade_id" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTradeSort("trade_id")}
                      >
                        #
                        {sortArrow(
                          simTradeSortCol,
                          "trade_id",
                          simTradeSortAsc
                        )}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTradeSortCol === "ticker" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTradeSort("ticker")}
                      >
                        Ticker
                        {sortArrow(simTradeSortCol, "ticker", simTradeSortAsc)}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTradeSortCol === "side" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTradeSort("side")}
                      >
                        Side
                        {sortArrow(simTradeSortCol, "side", simTradeSortAsc)}
                      </th>
                      <th
                        className={`sortable-th ${
                          simTradeSortCol === "entry_date"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimTradeSort("entry_date")}
                      >
                        Entry → Exit
                        {sortArrow(
                          simTradeSortCol,
                          "entry_date",
                          simTradeSortAsc
                        )}
                      </th>
                      <th>Entry / Exit Price</th>
                      <th>Pred Price (Ret)</th>
                      <th
                        className={`sortable-th ${
                          simTradeSortCol === "gross_pnl" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTradeSort("gross_pnl")}
                      >
                        Gross P&amp;L
                        {sortArrow(
                          simTradeSortCol,
                          "gross_pnl",
                          simTradeSortAsc
                        )}
                      </th>
                      <th>Fees + Tax</th>
                      <th
                        className={`sortable-th ${
                          simTradeSortCol === "net_pnl" ? "sorted-active" : ""
                        }`}
                        onClick={() => toggleSimTradeSort("net_pnl")}
                      >
                        Net P&amp;L
                        {sortArrow(simTradeSortCol, "net_pnl", simTradeSortAsc)}
                      </th>
                      <th>Exit Reason</th>
                      <th
                        className={`sortable-th ${
                          simTradeSortCol === "net_capital_after"
                            ? "sorted-active"
                            : ""
                        }`}
                        onClick={() => toggleSimTradeSort("net_capital_after")}
                      >
                        Net Equity
                        {sortArrow(
                          simTradeSortCol,
                          "net_capital_after",
                          simTradeSortAsc
                        )}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedSimTrades.length === 0 ? (
                      <tr>
                        <td
                          colSpan={10}
                          className="muted"
                          style={{ textAlign: "center", padding: "2rem" }}
                        >
                          No trades recorded for this method.
                        </td>
                      </tr>
                    ) : (
                      sortedSimTrades.map((tr) => {
                        const netCls = tr.net_pnl >= 0 ? "dir-up" : "dir-down";
                        const grossCls =
                          tr.gross_pnl >= 0 ? "dir-up" : "dir-down";
                        const totalCosts =
                          (tr.commission_cost || 0) +
                          (tr.slippage_cost || 0) +
                          (tr.fx_cost || 0) +
                          (tr.tax_paid || 0);
                        return (
                          <tr key={tr.trade_id}>
                            <td>#{tr.trade_id}</td>
                            <td>
                              <strong>{tr.ticker}</strong>
                            </td>
                            <td>
                              <span
                                className="type-pill"
                                style={
                                  tr.side === "SHORT" || tr.direction === -1
                                    ? {
                                        background: "rgba(249, 115, 22, 0.18)",
                                        color: "#fdba74",
                                        border:
                                          "1px solid rgba(249, 115, 22, 0.4)",
                                      }
                                    : {
                                        background: "rgba(34, 197, 94, 0.16)",
                                        color: "#4ade80",
                                        border:
                                          "1px solid rgba(34, 197, 94, 0.35)",
                                      }
                                }
                              >
                                {tr.side === "SHORT" || tr.direction === -1
                                  ? "SHORT ↓"
                                  : "LONG ↑"}
                              </span>
                            </td>
                            <td>
                              {tr.entry_date} → {tr.exit_date}
                            </td>
                            <td>
                              {Number(tr.entry_price).toFixed(2)} →{" "}
                              <strong>
                                {Number(tr.exit_price).toFixed(2)}
                              </strong>
                            </td>
                            <td>
                              <strong>
                                {tr.predicted_price
                                  ? Number(tr.predicted_price).toFixed(2)
                                  : "—"}
                              </strong>{" "}
                              <span className="muted">
                                ({tr.predicted_return_pct})
                              </span>
                            </td>
                            <td className={grossCls}>
                              {tr.gross_pnl >= 0 ? "+" : ""}
                              {fmtMoney(tr.gross_pnl)} (
                              {tr.actual_gross_return_pct})
                            </td>
                            <td style={{ color: "#fca5a5" }}>
                              -{fmtMoney(totalCosts)}
                            </td>
                            <td className={netCls}>
                              <strong>
                                {tr.net_pnl >= 0 ? "+" : ""}
                                {fmtMoney(tr.net_pnl)} ({tr.net_return_pct})
                              </strong>
                            </td>
                            <td>{tr.exit_reason}</td>
                            <td>
                              <strong>{fmtMoney(tr.net_capital_after)}</strong>
                            </td>
                          </tr>
                        );
                      })
                    )}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ==================== PAGE 4: STOCKS, PRICES & INDICATORS ==================== */}
      {activePage === "data" && (
        <div className="workspace workspace-split-wide">
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                Stocks, Prices &amp; Indicators API Console
              </div>
            </div>
            <div className="panel-scroll">
              {/* SECTION A: YFINANCE MQTT DATA COLLECTION */}
              <div className="endpoint-section">
                <div className="endpoint-section-header">
                  <span className="endpoint-section-title">
                    1. Yfinance Data Pull (MQTT Async Jobs)
                  </span>
                </div>
                <div className="endpoint-card-list">
                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-post">POST</span>
                        <span className="endpoint-path">/stocks/fetch</span>
                      </div>
                      <button
                        className="btn btn-primary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "POST",
                            "/stocks/fetch",
                            "Fetch all missing stock metadata from Yfinance API"
                          )
                        }
                      >
                        Fetch Missing Stocks
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Fetch company profiles and metadata for all missing
                      tickers from Yfinance into <code>stocks</code>.
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-post">POST</span>
                        <span className="endpoint-path">/stocks/prices</span>
                      </div>
                      <button
                        className="btn btn-primary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "POST",
                            "/stocks/prices",
                            "Pull historical OHLCV prices for all stocks"
                          )
                        }
                      >
                        Pull All Prices
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Download full daily OHLCV price history for all registered
                      stocks into <code>stock_prices</code>.
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-post">POST</span>
                        <span className="endpoint-path">
                          /stocks/prices/with-records
                        </span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "POST",
                            "/stocks/prices/with-records",
                            "Incremental price update for stocks that already have price records"
                          )
                        }
                      >
                        Update Existing Prices
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Incremental sync: fetch only recent missing sessions for
                      stocks that already have price history.
                    </div>
                  </div>
                </div>
              </div>

              {/* SECTION B: SINGLE TICKER FETCH & LOOKUP */}
              <div className="endpoint-section">
                <div className="endpoint-section-header">
                  <span className="endpoint-section-title">
                    2. Single Ticker Fetch &amp; Lookup
                  </span>
                </div>
                <div className="form-group" style={{ marginBottom: "0.45rem" }}>
                  <input
                    type="text"
                    list="tickerList"
                    placeholder="Enter Target Ticker (e.g. AAPL or CDR.WA)"
                    value={singleFetchTicker}
                    onChange={(e) => {
                      setSingleFetchTicker(e.target.value);
                      setContinuityTicker(e.target.value);
                    }}
                  />
                </div>
                <div className="endpoint-card-list">
                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">
                          /stocks/&#123;ticker&#125;
                        </span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          const t =
                            singleFetchTicker.trim() ||
                            tickerInput.trim() ||
                            tickersList[0] ||
                            "CDR.WA";
                          callStockPipelineEndpoint(
                            "GET",
                            `/stocks/${encodeURIComponent(t)}`,
                            `Trigger MQTT metadata & price fetch for ${t}`
                          );
                        }}
                      >
                        Fetch Ticker via MQTT
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">
                          /stocks/ticker/&#123;ticker&#125;
                        </span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          const t =
                            singleFetchTicker.trim() ||
                            tickerInput.trim() ||
                            tickersList[0] ||
                            "CDR.WA";
                          callStockPipelineEndpoint(
                            "GET",
                            `/stocks/ticker/${encodeURIComponent(t)}`,
                            `Inspect PostgreSQL stock record for ${t}`
                          );
                        }}
                      >
                        Inspect DB Record
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              {/* SECTION C: TECHNICAL INDICATORS & CONTINUITY */}
              <div className="endpoint-section">
                <div className="endpoint-section-header">
                  <span className="endpoint-section-title">
                    3. Technical Indicators &amp; Date Continuity
                  </span>
                </div>
                <div className="endpoint-card-list">
                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-post">POST</span>
                        <span className="endpoint-path">
                          /stocks/indicators/calculate
                        </span>
                      </div>
                      <button
                        className="btn btn-purple btn-sm"
                        onClick={() =>
                          triggerIndicatorCalculation(
                            "/stocks/indicators/calculate"
                          )
                        }
                      >
                        Calculate Indicators
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-post">POST</span>
                        <span className="endpoint-path">
                          /stocks/prices/indicators
                        </span>
                      </div>
                      <button
                        className="btn btn-purple btn-sm"
                        onClick={() =>
                          triggerIndicatorCalculation(
                            "/stocks/prices/indicators"
                          )
                        }
                      >
                        Sync Price Indicators
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">
                          /stocks/prices/indicators/continuity
                        </span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "GET",
                            "/stocks/prices/indicators/continuity",
                            "Verify trading session date continuity across all tickers"
                          )
                        }
                      >
                        Check All Continuity
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">
                          /continuity/&#123;ticker&#125;
                        </span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          const t =
                            continuityTicker.trim() ||
                            singleFetchTicker.trim() ||
                            tickerInput.trim() ||
                            tickersList[0] ||
                            "CDR.WA";
                          callStockPipelineEndpoint(
                            "GET",
                            `/stocks/prices/indicators/continuity/${encodeURIComponent(
                              t
                            )}`,
                            `Check trading date continuity for ${t}`
                          );
                        }}
                      >
                        Check Ticker Continuity
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              {/* SECTION D: DATABASE TABLE INSPECTOR */}
              <div className="endpoint-section">
                <div className="endpoint-section-header">
                  <span className="endpoint-section-title">
                    4. Inspect PostgreSQL Tables
                  </span>
                </div>
                <div className="endpoint-card-list">
                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">/stocks</span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "GET",
                            "/stocks",
                            "Fetch all stock rows from PostgreSQL"
                          )
                        }
                      >
                        List All Stocks
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">/stocks/tickers</span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "GET",
                            "/stocks/tickers",
                            "Fetch all ticker symbols from PostgreSQL"
                          )
                        }
                      >
                        List All Tickers
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">/stocks/names</span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "GET",
                            "/stocks/names",
                            "Fetch ticker -> company name dictionary"
                          )
                        }
                      >
                        Ticker → Name Map
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">
                          /stocks/prices/&#123;stockId&#125;
                        </span>
                      </div>
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: "0.35rem",
                        }}
                      >
                        <input
                          type="number"
                          placeholder="Stock ID"
                          value={priceLookupStockId}
                          onChange={(e) =>
                            setPriceLookupStockId(e.target.value)
                          }
                          style={{
                            width: "78px",
                            padding: "0.2rem 0.4rem",
                            fontSize: "0.73rem",
                          }}
                        />
                        <button
                          className="btn btn-secondary btn-sm"
                          onClick={() => {
                            const sid = priceLookupStockId.trim() || "1";
                            callStockPipelineEndpoint(
                              "GET",
                              `/stocks/prices/${encodeURIComponent(sid)}`,
                              `Fetch historical OHLCV prices for stock_id=${sid}`
                            );
                          }}
                        >
                          View Prices
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* SECTION E: DANGER ZONE */}
              <div
                className="endpoint-section"
                style={{
                  borderColor: "rgba(239, 68, 68, 0.4)",
                  marginBottom: 0,
                }}
              >
                <div className="endpoint-section-header">
                  <span
                    className="endpoint-section-title"
                    style={{ color: "#fca5a5" }}
                  >
                    5. Danger Zone — Table Maintenance (Requires &quot;im
                    sure&quot;)
                  </span>
                </div>
                <div className="endpoint-card-list">
                  <div className="endpoint-card danger-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-delete">DELETE</span>
                        <span className="endpoint-path">
                          /stocks/prices/clear
                        </span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        style={{
                          borderColor: "rgba(239, 68, 68, 0.5)",
                          color: "#fca5a5",
                        }}
                        onClick={() => {
                          setPendingDeleteAction({
                            path: "/stocks/prices/clear",
                            description:
                              "Clear all rows from stock_prices table",
                            label:
                              "DELETE /stocks/prices/clear (All Price History)",
                          });
                          setDeleteConfirmText("");
                        }}
                      >
                        Clear Price History...
                      </button>
                    </div>
                  </div>

                  <div className="endpoint-card danger-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-delete">DELETE</span>
                        <span className="endpoint-path">/stocks</span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        style={{
                          borderColor: "rgba(239, 68, 68, 0.5)",
                          color: "#fca5a5",
                        }}
                        onClick={() => {
                          setPendingDeleteAction({
                            path: "/stocks",
                            description:
                              "Delete all stocks and cascade-clear records",
                            label:
                              "DELETE /stocks (All Stocks & Cascaded Data)",
                          });
                          setDeleteConfirmText("");
                        }}
                      >
                        Delete All Stocks...
                      </button>
                    </div>
                  </div>
                </div>

                {pendingDeleteAction && (
                  <div className="delete-confirm-box">
                    <div className="delete-confirm-title">
                      ⚠ Confirm Destructive Action: {pendingDeleteAction.label}
                    </div>
                    <div className="endpoint-desc" style={{ color: "#fecaca" }}>
                      Type <code>im sure</code> below to unlock the delete
                      button:
                    </div>
                    <input
                      type="text"
                      placeholder='Type "im sure" to confirm...'
                      value={deleteConfirmText}
                      onChange={(e) => setDeleteConfirmText(e.target.value)}
                      autoFocus
                    />
                    <div className="btn-group">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          setPendingDeleteAction(null);
                          setDeleteConfirmText("");
                        }}
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={
                          deleteConfirmText.trim().toLowerCase() !==
                            "im sure" &&
                          deleteConfirmText.trim().toLowerCase() !== "i'm sure"
                        }
                        style={{
                          background:
                            deleteConfirmText.trim().toLowerCase() ===
                              "im sure" ||
                            deleteConfirmText.trim().toLowerCase() ===
                              "i'm sure"
                              ? "var(--red)"
                              : "rgba(239, 68, 68, 0.2)",
                          color: "#ffffff",
                          cursor:
                            deleteConfirmText.trim().toLowerCase() ===
                              "im sure" ||
                            deleteConfirmText.trim().toLowerCase() ===
                              "i'm sure"
                              ? "pointer"
                              : "not-allowed",
                        }}
                        onClick={() => {
                          const normalized = deleteConfirmText
                            .trim()
                            .toLowerCase();
                          if (
                            normalized !== "im sure" &&
                            normalized !== "i'm sure"
                          ) {
                            return;
                          }
                          const act = pendingDeleteAction;
                          setPendingDeleteAction(null);
                          setDeleteConfirmText("");
                          callStockPipelineEndpoint(
                            "DELETE",
                            act.path,
                            act.description
                          );
                        }}
                      >
                        Confirm Permanent Delete
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Right: Data Inspector Output */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">{dataInspectorTitle}</div>
              <div
                style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}
              >
                <span className="muted">
                  {Array.isArray(dataInspectorPayload)
                    ? `${dataInspectorPayload.length} record(s)`
                    : dataInspectorPayload &&
                      typeof dataInspectorPayload === "object"
                    ? `${Object.keys(dataInspectorPayload).length} key(s)`
                    : ""}
                </span>
                {dataInspectorPayload !== null && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      setDataInspectorPayload(null);
                      setDataInspectorTitle(
                        "Database Stocks, Prices & Indicators Inspector"
                      );
                    }}
                  >
                    Clear Output
                  </button>
                )}
              </div>
            </div>
            <pre className="json-viewer-full">
              {dataInspectorPayload !== null
                ? JSON.stringify(dataInspectorPayload, null, 2)
                : "Click any endpoint card button on the left to inspect database records, verify continuity, or trigger Yfinance/Indicator jobs."}
            </pre>
          </div>
        </div>
      )}

      {/* ==================== PAGE 5: LIVE LOGS & RAW JSON ==================== */}
      {activePage === "logs" && (
        <div className="workspace workspace-single">
          <div className="panel">
            <div className="panel-header">
              <div className="sub-tabs">
                <button
                  className={`sub-tab-btn ${
                    logsSubTab === "logs" ? "active" : ""
                  }`}
                  onClick={() => setLogsSubTab("logs")}
                >
                  &gt;_ Live Execution &amp; MQTT Telemetry Logs ({logs.length})
                </button>
                <button
                  className={`sub-tab-btn ${
                    logsSubTab === "json" ? "active" : ""
                  }`}
                  onClick={() => setLogsSubTab("json")}
                >
                  Raw MQTT Response JSON (model/result)
                </button>
              </div>

              <div
                style={{
                  display: "flex",
                  gap: "0.45rem",
                  alignItems: "center",
                }}
              >
                <label className="chip-label">
                  <input
                    type="checkbox"
                    checked={autoScrollLogs}
                    onChange={(e) => setAutoScrollLogs(e.target.checked)}
                  />{" "}
                  Auto-scroll
                </label>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => pollServerProgressAndLogs(true)}
                >
                  Sync Server Logs
                </button>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    setLogs([]);
                    addLog("INFO", "NextJS-UI", "Log console cleared.");
                  }}
                >
                  Clear
                </button>
              </div>
            </div>

            {logsSubTab === "logs" ? (
              <div className="log-stream-full" ref={logStreamRef}>
                {logs.map((entry) => (
                  <div key={entry.id} className="log-line">
                    <span className="log-ts">{entry.ts}</span>
                    <span className={`log-lvl lvl-${entry.level}`}>
                      {entry.level}
                    </span>
                    <span className="log-src">[{entry.source}]</span>
                    <span className="log-msg">{entry.message}</span>
                  </div>
                ))}
              </div>
            ) : (
              <pre className="json-viewer-full">
                {JSON.stringify(latestResponse || {}, null, 2)}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
