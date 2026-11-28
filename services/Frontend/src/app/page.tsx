"use client";

import React, { useEffect, useRef, useState } from "react";

const MODEL_KEYS_LIST = [
  "dummy",
  "momentum_baseline",
  "mean_reversion_baseline",
  "linear_regression",
  "ridge",
  "lasso",
  "elastic_net",
  "bayesian_ridge",
  "huber",
  "sgd_regressor",
  "random_forest",
  "extra_trees",
  "hist_gradient_boosting",
  "xgboost",
  "lightgbm",
  "catboost",
  "mlp_regressor",
  "voting_regressor",
  "dummy_classifier",
  "logistic_regression",
  "sgd_classifier",
  "random_forest_clf",
  "extra_trees_clf",
  "hist_gradient_boosting_clf",
  "xgboost_clf",
  "lightgbm_clf",
  "catboost_clf",
  "mlp_classifier",
  "voting_classifier",
];

interface LogEntry {
  id: number;
  ts: string;
  level: "INFO" | "SUCCESS" | "WARN" | "ERROR";
  source: string;
  message: string;
}

type ActivePage = "predict" | "train" | "data" | "logs";

const API_BASE = "/api/backend";

export default function HomePage() {
  // Top-level Navigation Menu State (no page scrolling)
  const [activePage, setActivePage] = useState<ActivePage>("predict");

  // Predict & Compare Controls
  const [stockIdInput, setStockIdInput] = useState<string>("");
  const [tickerInput, setTickerInput] = useState<string>("");
  const [maxStocksPredict, setMaxStocksPredict] = useState<string>("");
  const [tickersList, setTickersList] = useState<string[]>([]);
  const [availableStocksMeta, setAvailableStocksMeta] = useState<
    Array<{ stock_id: number; ticker: string; name: string; rows?: number }>
  >([]);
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

  // Progress Bar & Status Strip State
  const [percent, setPercent] = useState<number>(0);
  const [progressState, setProgressState] = useState<
    "idle" | "running" | "completed" | "error"
  >("idle");
  const [statusHtml, setStatusHtml] = useState<string>(
    "Ready. Choose a ticker/stock and run a prediction or comparison."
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
      "TrendMarket Compact Console initialized. Use the top menu to switch workspaces."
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
    targetMethods: string | string[],
    horizons: number[]
  ) => {
    stopAllTimers();
    opStartRef.current = performance.now();
    updateProgress(4, `${actionTitle} — Publishing MQTT message...`, "running");

    timerRef.current = setInterval(() => {
      if (!opStartRef.current) return;
      const elapsed = ((performance.now() - opStartRef.current) / 1000).toFixed(
        1
      );
      setElapsedSecStr(`${elapsed}s`);
    }, 100);

    pollRef.current = setInterval(() => pollServerProgressAndLogs(false), 700);

    let simStep = 0;
    const isCompare =
      targetMethods === "all" ||
      (Array.isArray(targetMethods) && targetMethods.length > 1);
    const methodsToTrace = isCompare
      ? MODEL_KEYS_LIST
      : [String(targetMethods)];

    simRef.current = setInterval(
      () => {
        simStep++;
        if (currentPctRef.current >= 93) return;

        if (simStep === 1) {
          updateProgress(
            14,
            "Querying PostgreSQL historical prices & technical indicators...",
            "running"
          );
          addLog(
            "INFO",
            "ModelService",
            `Querying PostgreSQL historical prices & indicators for horizons ${JSON.stringify(
              horizons
            )}...`
          );
        } else if (simStep === 2) {
          updateProgress(
            26,
            "Engineering return, volatility, technical & lag features...",
            "running"
          );
          addLog(
            "INFO",
            "FeatureBuilder",
            "Computing return windows, rolling volatility, RSI/MACD/Bollinger ratios, and lags (1..20d)..."
          );
        } else {
          const mIdx = simStep - 3;
          if (mIdx < methodsToTrace.length) {
            const mKey = methodsToTrace[mIdx];
            const pct = Math.min(
              92,
              28 + Math.round(((mIdx + 1) / methodsToTrace.length) * 64)
            );
            updateProgress(
              pct,
              `Running [${mIdx + 1}/${
                methodsToTrace.length
              }]: <code>${mKey}</code> (${horizons
                .map((h) => h + "d")
                .join(", ")})...`,
              "running"
            );
            if (
              !isCompare ||
              mIdx % 3 === 0 ||
              mIdx === methodsToTrace.length - 1
            ) {
              addLog(
                "INFO",
                "ModelRunner",
                `[${mIdx + 1}/${
                  methodsToTrace.length
                }] Evaluating '${mKey}' for horizons ${horizons
                  .map((h) => h + "d")
                  .join(", ")}...`
              );
            }
          }
        }
      },
      isCompare ? 230 : 300
    );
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
        if (p.status === "running" && p.percent > currentPctRef.current) {
          updateProgress(p.percent, p.message || "Processing...", "running");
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
      // First query ModelService /models/config which returns stocks guaranteed to have price rows in PostgreSQL
      const cfgResp = await fetch(`${API_BASE}/models/config`);
      if (cfgResp.ok) {
        const cfgData = await cfgResp.json();
        if (
          cfgData.status === "ok" &&
          Array.isArray(cfgData.available_stocks) &&
          cfgData.available_stocks.length > 0
        ) {
          const validTickers = cfgData.available_stocks.map(
            (s: any) => s.ticker
          );
          setTickersList(validTickers);
          setAvailableStocksMeta(cfgData.available_stocks);
          addLog(
            "INFO",
            "ModelService",
            `Loaded ${cfgData.available_stocks.length} valid stocks with price history. Leave Ticker empty to predict ALL valid tickers, or pick one.`
          );
          return;
        }
      }

      // Fallback to /stocks/tickers/with-prices or /stocks/tickers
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
        const tLabel = s.ticker ? `${s.ticker} (#${s.stock_id})` : `stock_id=${s.stock_id}`;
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
          `...and ${data.stocks.length - logLimit} more stocks predicted. Use the interactive table to sort, search, and drill down.`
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

  const runSingleOrSelectedPrediction = async (overridePayload?: Record<string, any>) => {
    if (selectedModel === "all" && !overridePayload?.model) {
      return runCompareAllMethods(overridePayload);
    }
    setActivePage("predict");
    const payload = overridePayload || buildRequestPayload(selectedModel);
    const targetLabel = payload.ticker
      ? `ticker=${payload.ticker}`
      : payload.stock_id
      ? `stock_id=${payload.stock_id}`
      : `ALL valid tickers${payload.max_stocks ? ` (limit=${payload.max_stocks})` : ""}`;
    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/predict -> MQTT 'model/predict' (${targetLabel}, model='${payload.model}', horizons=${JSON.stringify(
        payload.horizons
      )})`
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

  const runCompareAllMethods = async (overridePayload?: Record<string, any>) => {
    setActivePage("predict");
    const payload = overridePayload ? { ...overridePayload, model: "all" } : buildRequestPayload("all");
    const targetLabel = payload.ticker
      ? `ticker=${payload.ticker}`
      : payload.stock_id
      ? `stock_id=${payload.stock_id}`
      : `ALL valid tickers${payload.max_stocks ? ` (limit=${payload.max_stocks})` : ""}`;
    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/compare -> MQTT 'model/compare' (${targetLabel}, ALL 29 methods, horizons=${JSON.stringify(
        payload.horizons
      )})`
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
    addLog("INFO", "HTTP-Out", "GET /models/result/latest -> Fetching cached MQTT reply...");
    try {
      const resp = await fetch(`${API_BASE}/models/result/latest`);
      const data = await resp.json();
      if (data && Object.keys(data).length > 0) {
        addLog("SUCCESS", "Cache", `Loaded cached result (request_id=${data.request_id})`);
        handleApiResponse(data);
      } else {
        updateProgress(0, "No cached MQTT result in DBAccessService yet.", "completed");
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
        ? "WHOLE PostgreSQL Dataset (ALL Stocks)"
        : datasetSource === "database_subset"
        ? `PostgreSQL Subset (max_stocks=${trainPayload.max_stocks || "ALL"})`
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
        `${API_BASE}/models/train?waitForCompletion=${waitForTrainCompletion}&timeoutSeconds=900`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(trainPayload),
        }
      );
      const data = await resp.json();
      setLatestResponse((prev: any) => (waitForTrainCompletion ? data : prev || data));
      if (waitForTrainCompletion && data.status === "ok" && data.results_by_horizon) {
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
          `Training job accepted (request_id=${data.request_id}): ${data.message || "Running in background."}`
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
    addLog("INFO", "HTTP-Out", `POST ${endpoint} -> Starting indicator calculation...`);
    updateProgress(35, `Triggering indicator calculation (<code>POST ${endpoint}</code>)...`, "running");
    try {
      const resp = await fetch(`${API_BASE}${endpoint}`, { method: "POST" });
      const data = await resp.json();
      setDataInspectorTitle(`POST ${endpoint}`);
      setDataInspectorPayload(data);
      addLog("SUCCESS", "IndicatorSvc", `Status='${data.status}': ${data.message}`);
      updateProgress(100, `Indicator calculation: <strong>${data.status}</strong> — ${data.message}`, "completed");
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
    updateProgress(25, `${description} (<code>${method} ${path}</code>)...`, "running");
    try {
      const resp = await fetch(`${API_BASE}${path}`, { method });
      const text = await resp.text();
      let parsed: any = text;
      try {
        parsed = text ? JSON.parse(text) : { status: "ok", httpStatus: resp.status };
      } catch {
        parsed = { status: resp.ok ? "ok" : "error", httpStatus: resp.status, raw: text };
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

  // Collect all distinct prediction methods present across the loaded stocks for the active horizon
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
      const mArr: any[] = st.horizons?.[predictSubTab]?.predictions_by_method || [];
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
      setMethodSortAsc(col === "rank" || col === "model_name" || col === "val_mae");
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

  // Build All-Tickers Overview rows for the active horizon tab (supporting either Consensus across all methods OR a single selected method)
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

      const closeNum = st.close !== null && st.close !== undefined ? Number(st.close) : null;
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
        single_method_val_cat_acc: singleMethodPred?.val_category_accuracy ?? null,
        single_method_val_dir_acc: singleMethodPred?.val_direction_accuracy ?? null,
        single_method_val_mae: singleMethodPred?.val_mae ?? null,
      };
    })
    .filter((row): row is NonNullable<typeof row> => row !== null)
    .filter((row) => {
      if (tickerSearchQuery.trim()) {
        const q = tickerSearchQuery.trim().toLowerCase();
        const match =
          row.ticker.toLowerCase().includes(q) ||
          row.name.toLowerCase().includes(q) ||
          String(row.stock_id).includes(q);
        if (!match) return false;
      }
      if (directionFilter !== "ALL" && row.majority_direction !== directionFilter) {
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

  // Build filtered & sorted methods rows for the active stock (including predicted_price and predicted_price_change)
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

  // Aggregate summary across all predicted stocks when viewing All-Tickers Overview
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

  return (
    <div className="app-shell">
      {/* 1. Compact Top Navigation Bar */}
      <header className="top-bar">
        <div className="brand">
          <span className="brand-badge">TM</span>
          <h1>TrendMarket AI Console</h1>
        </div>

        <nav className="nav-menu">
          <button
            className={`nav-btn ${activePage === "predict" ? "active" : ""}`}
            onClick={() => setActivePage("predict")}
            title="Switch to Predict & Compare workspace to run single-method or 29-method forecasts and inspect predicted prices across all valid tickers"
          >
            1. Predict &amp; Compare
          </button>
          <button
            className={`nav-btn ${activePage === "train" ? "active" : ""}`}
            onClick={() => setActivePage("train")}
            title="Switch to Train, Splits & Categories workspace to configure return thresholds and trigger walk-forward model training"
          >
            2. Train, Splits &amp; Categories
          </button>
          <button
            className={`nav-btn ${activePage === "data" ? "active" : ""}`}
            onClick={() => setActivePage("data")}
            title="Switch to Stocks, Prices & Indicators workspace to pull Yfinance data, compute technical indicators, and inspect PostgreSQL tables"
          >
            3. Stocks, Prices &amp; Indicators
          </button>
          <button
            className={`nav-btn ${activePage === "logs" ? "active" : ""}`}
            onClick={() => setActivePage("logs")}
            title="Switch to Live Logs & JSON workspace to view real-time MQTT telemetry logs and raw JSON payloads"
          >
            4. Live Logs &amp; JSON ({logs.length})
          </button>
        </nav>

        <div className="header-actions">
          <button
            className="btn btn-secondary btn-sm"
            onClick={loadConfig}
            title="Query ModelService via MQTT (GET /models/config) to synchronize active return category thresholds, available dataframes, and default horizons"
          >
            Sync Config
          </button>
          <button
            className="btn btn-secondary btn-sm"
            onClick={fetchLatestResult}
            title="Fetch the most recent cached MQTT response from DBAccessService (GET /models/result/latest) without re-running models"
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

      {/* 3. Main Viewport Workspace (Switches by activePage, Zero Window Scrolling) */}

      {/* ==================== PAGE 1: PREDICT & COMPARE ==================== */}
      {activePage === "predict" && (
        <div className="workspace workspace-split">
          {/* Left Control Panel */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">Prediction Controls</div>
            </div>
            <div className="panel-scroll">
              <div className="form-group">
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    marginBottom: "0.28rem",
                  }}
                >
                  <label style={{ marginBottom: 0 }}>
                    Ticker or Stock ID{" "}
                    <span className="muted" style={{ textTransform: "none" }}>
                      (Empty = ALL Valid)
                    </span>
                  </label>
                  {(tickerInput || stockIdInput) && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      style={{ padding: "0.12rem 0.45rem", fontSize: "0.68rem" }}
                      onClick={() => {
                        setTickerInput("");
                        setStockIdInput("");
                      }}
                      title="Clear the selected ticker/stock ID so predictions run across ALL valid tickers in PostgreSQL"
                    >
                      ✕ Clear (All Tickers)
                    </button>
                  )}
                </div>
                <div className="row-2">
                  <input
                    type="text"
                    list="tickerList"
                    placeholder="ALL Valid Tickers (or e.g. MAIR)"
                    value={tickerInput}
                    onChange={(e) => {
                      const val = e.target.value;
                      setTickerInput(val);
                      const found = availableStocksMeta.find(
                        (s) => s.ticker.toLowerCase() === val.trim().toLowerCase()
                      );
                      setStockIdInput(found ? String(found.stock_id) : "");
                    }}
                  />
                  <input
                    type="number"
                    placeholder="Or Stock ID (Empty=ALL)"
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
                  <datalist id="tickerList">
                    {tickersList.map((t) => (
                      <option key={t} value={t} />
                    ))}
                  </datalist>
                </div>
                {!tickerInput.trim() && !stockIdInput.trim() && (
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.5rem",
                      marginTop: "0.4rem",
                    }}
                  >
                    <span className="muted" style={{ fontSize: "0.71rem" }}>
                      Mode:{" "}
                      <strong style={{ color: "var(--accent)" }}>
                        All Valid Tickers ({availableStocksMeta.length || "DB"})
                      </strong>
                    </span>
                    <input
                      type="number"
                      placeholder="Max Limit (Empty = ALL)"
                      value={maxStocksPredict}
                      onChange={(e) => setMaxStocksPredict(e.target.value)}
                      style={{
                        width: "145px",
                        padding: "0.25rem 0.45rem",
                        fontSize: "0.73rem",
                      }}
                    />
                  </div>
                )}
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
                  <option value="all">★ Compare ALL 29 Methods</option>
                  <optgroup label="Gradient Boosting & Tree Regressors">
                    <option value="xgboost">XGBoost Regressor</option>
                    <option value="lightgbm">LightGBM Regressor</option>
                    <option value="catboost">CatBoost Regressor</option>
                    <option value="hist_gradient_boosting">
                      HistGradientBoosting
                    </option>
                    <option value="random_forest">Random Forest</option>
                    <option value="extra_trees">Extra Trees</option>
                    <option value="voting_regressor">
                      Voting Ensemble Regressor
                    </option>
                    <option value="mlp_regressor">MLP Neural Net</option>
                  </optgroup>
                  <optgroup label="Linear & Regularized Regressors">
                    <option value="ridge">Ridge Regression (L2)</option>
                    <option value="lasso">Lasso Regression (L1)</option>
                    <option value="elastic_net">ElasticNet (L1+L2)</option>
                    <option value="linear_regression">
                      Linear Regression (OLS)
                    </option>
                    <option value="bayesian_ridge">Bayesian Ridge</option>
                    <option value="huber">Huber Robust</option>
                    <option value="sgd_regressor">SGD Regressor</option>
                  </optgroup>
                  <optgroup label="Heuristic Baselines">
                    <option value="momentum_baseline">Momentum Baseline</option>
                    <option value="mean_reversion_baseline">
                      Mean-Reversion Baseline
                    </option>
                    <option value="dummy">Zero Baseline (0%)</option>
                  </optgroup>
                  <optgroup label="Native Multi-Class Classifiers (1..5)">
                    <option value="xgboost_clf">XGBoost Classifier</option>
                    <option value="lightgbm_clf">LightGBM Classifier</option>
                    <option value="catboost_clf">CatBoost Classifier</option>
                    <option value="hist_gradient_boosting_clf">
                      HistGradientBoosting Classifier
                    </option>
                    <option value="random_forest_clf">
                      Random Forest Classifier
                    </option>
                    <option value="extra_trees_clf">
                      Extra Trees Classifier
                    </option>
                    <option value="logistic_regression">
                      Logistic Regression
                    </option>
                    <option value="sgd_classifier">SGD Classifier</option>
                    <option value="mlp_classifier">MLP Classifier</option>
                    <option value="voting_classifier">
                      Soft-Voting Classifier
                    </option>
                    <option value="dummy_classifier">Dummy Classifier</option>
                  </optgroup>
                </select>
              </div>

              <div className="btn-group" style={{ marginBottom: "0.75rem" }}>
                <button
                  className="btn btn-primary"
                  onClick={() => runSingleOrSelectedPrediction()}
                  title="Run prediction using the selected method above (POST /models/predict) for the chosen ticker or all valid tickers"
                >
                  {tickerInput.trim() || stockIdInput.trim()
                    ? "Predict Selected Ticker"
                    : "Predict All Valid Tickers"}
                </button>
                <button
                  className="btn btn-purple"
                  onClick={() => runCompareAllMethods()}
                  title="Run and compare all 29 regression and classification methods (POST /models/compare) for the chosen ticker or all valid tickers"
                >
                  {tickerInput.trim() || stockIdInput.trim()
                    ? "Compare All 29 (1 Ticker)"
                    : "Compare All 29 (All Tickers)"}
                </button>
              </div>

              <div className="form-group" style={{ marginBottom: 0 }}>
                <label>Active Return Categories (1..{numCategories})</label>
                <div className="category-pills">
                  {categoryBins.map((b) => (
                    <div key={b.id} className={`cat-badge ${b.cls}`}>
                      <span>Cat {b.id}</span>
                      <span>{b.label}</span>
                    </div>
                  ))}
                </div>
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
                    title={`View predicted prices, returns, and categories for the ${parseInt(
                      hk,
                      10
                    )}-day ahead forecast horizon (${hk})`}
                  >
                    Day {parseInt(hk, 10)} Forecast ({hk})
                  </button>
                ))}
                <button
                  className={`sub-tab-btn ${
                    predictSubTab === "leaderboard" ? "active" : ""
                  }`}
                  onClick={() => setPredictSubTab("leaderboard")}
                  title="View walk-forward validation and held-out test accuracy metrics across all evaluated methods"
                >
                  Validation &amp; Test Leaderboard ({leaderboardRows.length})
                </button>
              </div>

              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "0.45rem",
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
                      title={
                        selectedSingleMethodMeta
                          ? `View all ${stocksList.length} tickers' predicted prices and returns from ${selectedSingleMethodMeta.model_name}`
                          : `View all ${stocksList.length} predicted tickers side-by-side with their latest close and predicted prices`
                      }
                    >
                      {selectedSingleMethodMeta
                        ? `All Tickers • ${selectedSingleMethodMeta.model_name} (${stocksList.length})`
                        : `All Tickers Table (${stocksList.length})`}
                    </button>
                    <button
                      type="button"
                      className={`sub-tab-btn ${
                        tableViewMode === "methods" ? "active" : ""
                      }`}
                      onClick={() => setTableViewMode("methods")}
                      title="Inspect all prediction methods and their predicted prices for the currently selected ticker"
                    >
                      Single Ticker Methods ({methodsList.length})
                    </button>
                  </>
                )}
                <span className="muted">
                  {currentStock
                    ? `${currentStock.ticker || `ID#${currentStock.stock_id}`}${
                        currentStock.close !== null &&
                        currentStock.close !== undefined
                          ? ` (Close: ${Number(currentStock.close).toFixed(2)})`
                          : ""
                      } • ${currentStock.datetime}`
                    : "No stock loaded yet"}
                </span>
              </div>
            </div>

            {predictSubTab !== "leaderboard" ? (
              <>
                {/* Interactive Toolbar: Select Single Ticker, Search, Filter Direction & Category */}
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
                        ★ View All Predicted Tickers ({stocksList.length})
                      </option>
                      {stocksList.map((st) => {
                        const hInfo = st.horizons?.[predictSubTab]?.consensus;
                        const tName = st.ticker || `ID#${st.stock_id}`;
                        const retStr = hInfo?.mean_predicted_return_pct || "";
                        return (
                          <option key={st.stock_id} value={String(st.stock_id)}>
                            {tName} (#{st.stock_id}) {retStr ? `• ${retStr}` : ""}
                          </option>
                        );
                      })}
                    </select>

                    {/* Method Filter Dropdown: View All Methods vs Only 1 Prediction Method across ALL Tickers */}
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
                      title="Select a single prediction method to view all predicted prices across every ticker from that method's perspective"
                    >
                      <option value="ALL">
                        ★ All Prediction Methods ({availableMethodsInResult.length || 29})
                      </option>
                      {availableMethodsInResult.map((m) => (
                        <option key={m.model_key} value={m.model_key}>
                          Method: {m.model_name} (
                          {m.model_type === "classification" ? "CLF" : "REG"})
                        </option>
                      ))}
                    </select>

                    {tableViewMode === "tickers" ? (
                      <input
                        type="text"
                        className="toolbar-input"
                        placeholder="Search ticker, name or ID..."
                        value={tickerSearchQuery}
                        onChange={(e) => setTickerSearchQuery(e.target.value)}
                      />
                    ) : (
                      <>
                        <input
                          type="text"
                          className="toolbar-input"
                          placeholder="Search method name..."
                          value={methodSearchQuery}
                          onChange={(e) => setMethodSearchQuery(e.target.value)}
                        />
                        <select
                          className="toolbar-select"
                          value={methodTypeFilter}
                          onChange={(e) => setMethodTypeFilter(e.target.value)}
                        >
                          <option value="ALL">All Types (REG + CLF)</option>
                          <option value="regression">Regressors (REG)</option>
                          <option value="classification">Classifiers (CLF)</option>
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
                      <option value="ALL">All Categories (1..{numCategories})</option>
                      {categoryBins.map((b) => (
                        <option key={b.id} value={String(b.id)}>
                          Cat {b.id}: {b.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="table-toolbar-right">
                    {activeMethodFilter !== "ALL" && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        style={{
                          borderColor: "var(--accent)",
                          color: "var(--accent)",
                        }}
                        onClick={() => setActiveMethodFilter("ALL")}
                        title="Clear the single-method filter and show consensus predictions across all 29 methods"
                      >
                        ✕ Show All {availableMethodsInResult.length} Methods (Viewing:{" "}
                        {selectedSingleMethodMeta?.model_name})
                      </button>
                    )}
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
                        title="Reset all active search queries, direction filters, category filters, and method filters"
                      >
                        Reset Filters
                      </button>
                    )}
                    {tableViewMode === "methods" && currentStock && (
                      <>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => {
                            const tStr =
                              currentStock.ticker &&
                              !String(currentStock.ticker).startsWith("ID#")
                                ? currentStock.ticker
                                : "";
                            setTickerInput(tStr);
                            setStockIdInput(String(currentStock.stock_id));
                          }}
                          title="Set this ticker in the left-hand Prediction Controls input box for subsequent single-stock runs"
                        >
                          Use Only {currentStock.ticker || `#${currentStock.stock_id}`} in Controls
                        </button>
                        {stocksList.length > 1 && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => setTableViewMode("tickers")}
                            title="Return to the All Tickers Overview table showing predicted prices for all stocks"
                          >
                            ← Back to All Tickers ({stocksList.length})
                          </button>
                        )}
                      </>
                    )}
                  </div>
                </div>

                {tableViewMode === "tickers" ? (
                  <>
                    {/* Aggregate Summary across all filtered tickers */}
                    <div className="consensus-grid">
                      <div className="stat-box">
                        <div className="stat-label">Predicted Tickers</div>
                        <div className="stat-value">
                          {tickerOverviewRows.length}{" "}
                          <span className="muted" style={{ fontSize: "0.78rem" }}>
                            / {stocksList.length} total
                          </span>
                        </div>
                        <div className="stat-sub">
                          Click any column header to sort or any row to inspect
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">Cross-Market Mean Return</div>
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
                              {allTickersStats.topBull.mean_predicted_return_pct})
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          {allTickersStats?.topBull
                            ? `${allTickersStats.topBull.majority_vote_category_label}`
                            : "—"}
                        </div>
                      </div>

                      <div className="stat-box">
                        <div className="stat-label">Top Bearish Ticker</div>
                        <div className="stat-value">
                          {allTickersStats?.topBear ? (
                            <span className="dir-down">
                              {allTickersStats.topBear.ticker} (
                              {allTickersStats.topBear.mean_predicted_return_pct})
                            </span>
                          ) : (
                            "—"
                          )}
                        </div>
                        <div className="stat-sub">
                          {allTickersStats?.topBear
                            ? `${allTickersStats.topBear.majority_vote_category_label}`
                            : "—"}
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
                            style={{ gap: "0.4rem", cursor: "pointer" }}
                            onClick={() =>
                              setCategoryFilter((prev) =>
                                prev === String(b.id) ? "ALL" : String(b.id)
                              )
                            }
                            title="Click to filter table by this category"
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
                                tickerSortCol === "ticker" ? "sorted-active" : ""
                              }`}
                              onClick={() => toggleTickerSort("ticker")}
                            >
                              Ticker{sortArrow(tickerSortCol, "ticker", tickerSortAsc)}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "stock_id" ? "sorted-active" : ""
                              }`}
                              onClick={() => toggleTickerSort("stock_id")}
                            >
                              ID{sortArrow(tickerSortCol, "stock_id", tickerSortAsc)}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "datetime" ? "sorted-active" : ""
                              }`}
                              onClick={() => toggleTickerSort("datetime")}
                            >
                              Session{sortArrow(tickerSortCol, "datetime", tickerSortAsc)}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "close" ? "sorted-active" : ""
                              }`}
                              onClick={() => toggleTickerSort("close")}
                              title="Sort by latest closing price from PostgreSQL"
                            >
                              Close{sortArrow(tickerSortCol, "close", tickerSortAsc)}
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
                              title="Sort by predicted target price: Close × (1 + Predicted Return)"
                            >
                              {selectedSingleMethodMeta
                                ? `${selectedSingleMethodMeta.model_name} Pred Price`
                                : "Pred Price"}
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
                              title="Sort by predicted price delta (Pred Price - Close)"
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
                              title="Sort by predicted percentage return"
                            >
                              {selectedSingleMethodMeta
                                ? `${selectedSingleMethodMeta.model_name} Return`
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
                                title="Sort by median predicted return across all methods"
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
                              {selectedSingleMethodMeta
                                ? "Predicted Category"
                                : "Majority Category"}
                              {sortArrow(
                                tickerSortCol,
                                "majority_vote_category",
                                tickerSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                tickerSortCol === "category_agreement_ratio"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleTickerSort("category_agreement_ratio")
                              }
                            >
                              Cat Agree
                              {sortArrow(
                                tickerSortCol,
                                "category_agreement_ratio",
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
                                  ? 'Leave Ticker empty and click "Predict All Valid Tickers" or "Compare All 29" to predict all valid stocks.'
                                  : "No tickers match the current search/filter criteria."}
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
                                  title="Click to inspect all method predictions for this ticker"
                                >
                                  <td>
                                    <strong>{r.ticker}</strong>
                                    {r.name && r.name !== r.ticker && (
                                      <div
                                        className="muted"
                                        style={{
                                          fontSize: "0.68rem",
                                          maxWidth: "150px",
                                          overflow: "hidden",
                                          textOverflow: "ellipsis",
                                          whiteSpace: "nowrap",
                                        }}
                                      >
                                        {r.name}
                                      </div>
                                    )}
                                  </td>
                                  <td>#{r.stock_id}</td>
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
                                    {(r.category_agreement_ratio * 100).toFixed(
                                      0
                                    )}
                                    % ({r.methods_count})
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
                                  <td
                                    onClick={(e) => e.stopPropagation()}
                                    style={{ whiteSpace: "nowrap" }}
                                  >
                                    <button
                                      type="button"
                                      className="btn btn-secondary btn-sm"
                                      style={{
                                        padding: "0.18rem 0.45rem",
                                        fontSize: "0.7rem",
                                        marginRight: "0.3rem",
                                      }}
                                      onClick={() => {
                                        setActiveStockId(r.stock_id);
                                        setTableViewMode("methods");
                                      }}
                                      title={`View all 29 method predictions and predicted prices for ${r.ticker}`}
                                    >
                                      Methods
                                    </button>
                                    <button
                                      type="button"
                                      className="btn btn-primary btn-sm"
                                      style={{
                                        padding: "0.18rem 0.45rem",
                                        fontSize: "0.7rem",
                                      }}
                                      onClick={() => {
                                        const cleanTicker = !r.ticker.startsWith(
                                          "ID#"
                                        )
                                          ? r.ticker
                                          : "";
                                        setTickerInput(cleanTicker);
                                        setStockIdInput(String(r.stock_id));
                                        runCompareAllMethods({
                                          horizons: selectedHorizons,
                                          thresholds: parseThresholds(),
                                          include_metrics: true,
                                          stock_id: r.stock_id,
                                          ...(cleanTicker
                                            ? { ticker: cleanTicker }
                                            : {}),
                                        });
                                      }}
                                      title={`Isolate ${r.ticker} (#${r.stock_id}) and run a dedicated 29-method comparison for only this stock`}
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
                    {/* Single Ticker Consensus & Method Comparison Table */}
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
                        <div className="stat-label">Mean Predicted Return &amp; Price</div>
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
                                    (1.0 + Number(consensus.mean_predicted_return))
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

                    <div className="vote-bars">
                      {categoryBins.map((b) => {
                        const cnt =
                          consensus.category_votes?.[`category_${b.id}`] || 0;
                        return (
                          <span
                            key={b.id}
                            className={`cat-badge ${b.cls}`}
                            style={{ gap: "0.4rem", cursor: "pointer" }}
                            onClick={() =>
                              setCategoryFilter((prev) =>
                                prev === String(b.id) ? "ALL" : String(b.id)
                              )
                            }
                            title="Click to filter methods by this category"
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
                                methodSortCol === "rank" ? "sorted-active" : ""
                              }`}
                              onClick={() => toggleMethodSort("rank")}
                            >
                              Rank{sortArrow(methodSortCol, "rank", methodSortAsc)}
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
                            <th
                              className={`sortable-th ${
                                methodSortCol === "model_type"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() => toggleMethodSort("model_type")}
                            >
                              Type
                              {sortArrow(
                                methodSortCol,
                                "model_type",
                                methodSortAsc
                              )}
                            </th>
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
                              title="Sort by predicted target price: Close × (1 + Predicted Return)"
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
                            <th
                              className={`sortable-th ${
                                methodSortCol === "predicted_direction"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleMethodSort("predicted_direction")
                              }
                            >
                              Dir
                              {sortArrow(
                                methodSortCol,
                                "predicted_direction",
                                methodSortAsc
                              )}
                            </th>
                            <th
                              className={`sortable-th ${
                                methodSortCol === "predicted_category"
                                  ? "sorted-active"
                                  : ""
                              }`}
                              onClick={() =>
                                toggleMethodSort("predicted_category")
                              }
                            >
                              Category
                              {sortArrow(
                                methodSortCol,
                                "predicted_category",
                                methodSortAsc
                              )}
                            </th>
                            <th>Class Probabilities</th>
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
                              {sortArrow(methodSortCol, "val_mae", methodSortAsc)}
                            </th>
                            <th>Val F1{sortArrow(methodSortCol, "val_macro_f1", methodSortAsc)}</th>
                            <th>Isolate</th>
                          </tr>
                        </thead>
                        <tbody>
                          {filteredSortedMethods.length === 0 ? (
                            <tr>
                              <td
                                colSpan={12}
                                className="muted"
                                style={{ textAlign: "center", padding: "2rem" }}
                              >
                                {methodsList.length === 0
                                  ? 'Click "Predict" or "Compare All 29" on the left to view predictions.'
                                  : "No methods match the current filter criteria."}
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
                              const isOnlyThisMethod =
                                activeMethodFilter === m.model_key;

                              let probaNode: React.ReactNode = (
                                <span className="muted">Derived</span>
                              );
                              if (m.category_probabilities) {
                                probaNode = Object.entries(
                                  m.category_probabilities
                                )
                                  .map(
                                    ([k, v]) =>
                                      `C${k.replace("category_", "")}:${(
                                        Number(v) * 100
                                      ).toFixed(0)}%`
                                  )
                                  .join(" ");
                              }

                              return (
                                <tr
                                  key={m.model_key}
                                  className={`clickable-row ${
                                    isOnlyThisMethod ? "selected-row" : ""
                                  }`}
                                  onClick={() =>
                                    setActiveMethodFilter((prev) =>
                                      prev === m.model_key ? "ALL" : m.model_key
                                    )
                                  }
                                  title="Click to isolate only this prediction method (or click again to show all)"
                                >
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
                                      {m.predicted_price !== null &&
                                      m.predicted_price !== undefined
                                        ? Number(m.predicted_price).toFixed(2)
                                        : "—"}
                                    </strong>
                                    {m.predicted_price_change !== null &&
                                      m.predicted_price_change !== undefined && (
                                        <span
                                          className="muted"
                                          style={{
                                            marginLeft: "0.28rem",
                                            fontSize: "0.68rem",
                                          }}
                                        >
                                          ({m.predicted_price_change >= 0 ? "+" : ""}
                                          {Number(
                                            m.predicted_price_change
                                          ).toFixed(2)}
                                          )
                                        </span>
                                      )}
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
                                  <td style={{ fontSize: "0.71rem" }}>
                                    {probaNode}
                                  </td>
                                  <td>{fmtPct(m.val_category_accuracy)}</td>
                                  <td>{fmtPct(m.val_direction_accuracy)}</td>
                                  <td>{fmtNum(m.val_mae)}</td>
                                  <td>{fmtNum(m.val_macro_f1)}</td>
                                  <td
                                    onClick={(e) => e.stopPropagation()}
                                    style={{ whiteSpace: "nowrap" }}
                                  >
                                    <button
                                      type="button"
                                      className={`btn btn-sm ${
                                        isOnlyThisMethod
                                          ? "btn-primary"
                                          : "btn-secondary"
                                      }`}
                                      style={{
                                        padding: "0.16rem 0.45rem",
                                        fontSize: "0.69rem",
                                        marginRight: "0.28rem",
                                      }}
                                      onClick={() => {
                                        setActiveMethodFilter((prev) =>
                                          prev === m.model_key
                                            ? "ALL"
                                            : m.model_key
                                        );
                                        setSelectedModel(m.model_key);
                                      }}
                                      title={`Filter this table to view only ${m.model_name}`}
                                    >
                                      {isOnlyThisMethod
                                        ? "Showing All"
                                        : "Only This"}
                                    </button>
                                    {stocksList.length > 1 && (
                                      <button
                                        type="button"
                                        className="btn btn-purple btn-sm"
                                        style={{
                                          padding: "0.16rem 0.45rem",
                                          fontSize: "0.69rem",
                                        }}
                                        onClick={() => {
                                          setActiveMethodFilter(m.model_key);
                                          setSelectedModel(m.model_key);
                                          setTableViewMode("tickers");
                                        }}
                                        title={`Switch to the All Tickers table and view all ${stocksList.length} predicted prices from ${m.model_name}'s perspective`}
                                      >
                                        All Tickers Prices ({stocksList.length})
                                      </button>
                                    )}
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
              </>
            ) : (
              <>
                <div className="table-toolbar">
                  <div className="table-toolbar-left">
                    <select
                      className="toolbar-select"
                      value={activeMethodFilter}
                      onChange={(e) => setActiveMethodFilter(e.target.value)}
                    >
                      <option value="ALL">
                        ★ All Prediction Methods ({availableMethodsInResult.length || 29})
                      </option>
                      {availableMethodsInResult.map((m) => (
                        <option key={m.model_key} value={m.model_key}>
                          Method: {m.model_name} (
                          {m.model_type === "classification" ? "CLF" : "REG"})
                        </option>
                      ))}
                    </select>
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
                        <th
                          className={`sortable-th ${
                            lbSortCol === "model_type" ? "sorted-active" : ""
                          }`}
                          onClick={() => toggleLbSort("model_type")}
                        >
                          Type{sortArrow(lbSortCol, "model_type", lbSortAsc)}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "hKey" ? "sorted-active" : ""
                          }`}
                          onClick={() => toggleLbSort("hKey")}
                        >
                          Horizon{sortArrow(lbSortCol, "hKey", lbSortAsc)}
                        </th>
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
                            lbSortCol === "val_within_1_category_accuracy"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() =>
                            toggleLbSort("val_within_1_category_accuracy")
                          }
                        >
                          Val ±1 Acc
                          {sortArrow(
                            lbSortCol,
                            "val_within_1_category_accuracy",
                            lbSortAsc
                          )}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "val_macro_f1" ? "sorted-active" : ""
                          }`}
                          onClick={() => toggleLbSort("val_macro_f1")}
                        >
                          Val Macro F1
                          {sortArrow(lbSortCol, "val_macro_f1", lbSortAsc)}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "val_cohen_kappa"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() => toggleLbSort("val_cohen_kappa")}
                        >
                          Val Kappa
                          {sortArrow(lbSortCol, "val_cohen_kappa", lbSortAsc)}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "val_direction_accuracy"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() =>
                            toggleLbSort("val_direction_accuracy")
                          }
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
                        <th
                          className={`sortable-th ${
                            lbSortCol === "test_category_accuracy"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() =>
                            toggleLbSort("test_category_accuracy")
                          }
                        >
                          Test Cat Acc
                          {sortArrow(
                            lbSortCol,
                            "test_category_accuracy",
                            lbSortAsc
                          )}
                        </th>
                        <th
                          className={`sortable-th ${
                            lbSortCol === "test_direction_accuracy"
                              ? "sorted-active"
                              : ""
                          }`}
                          onClick={() =>
                            toggleLbSort("test_direction_accuracy")
                          }
                        >
                          Test Dir Acc
                          {sortArrow(
                            lbSortCol,
                            "test_direction_accuracy",
                            lbSortAsc
                          )}
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredSortedLeaderboard.length === 0 ? (
                        <tr>
                          <td
                            colSpan={13}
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
                              <td>
                                {fmtPct(r.val_within_1_category_accuracy)}
                              </td>
                              <td>{fmtNum(r.val_macro_f1)}</td>
                              <td>{fmtNum(r.val_cohen_kappa)}</td>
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

              <div className="btn-group" style={{ marginBottom: "0.75rem" }}>
                <button
                  className="btn btn-secondary"
                  onClick={() => setCustomCategoriesMap(undefined)}
                  title="Preview how the comma-separated thresholds divide return percentages into category bins 1..K locally before saving"
                >
                  Preview Bins
                </button>
                <button
                  className="btn btn-primary"
                  onClick={saveThresholdsViaMqtt}
                  title="Publish the updated return category thresholds to ModelService via MQTT (POST /models/config) and persist to config.yaml"
                >
                  Save via MQTT
                </button>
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

          {/* Right: Dataframe & Date Split Selection */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                Train &amp; Test Dataframe Selection
              </div>
              <button
                className="btn btn-purple"
                onClick={triggerTraining}
                title="Dispatch a walk-forward training and evaluation job across all regression and classification models on the selected dataframe via MQTT (POST /models/train)"
              >
                Train All Models on Selected Dataframe
              </button>
            </div>

            <div className="panel-scroll">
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
                    <option value="3">3 Years Rolling Window (Default)</option>
                    <option value="5">5 Years Rolling Window</option>
                    <option value="0">All Available Historical Years</option>
                  </select>
                </div>
              </div>

              {datasetSource === "database_subset" && (
                <div className="row-2">
                  <div className="form-group">
                    <label>Max Stocks Limit (Empty = ALL Stocks)</label>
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
                      placeholder="e.g. CDR.WA, PKO.WA"
                      value={trainTickersFilter}
                      onChange={(e) => setTrainTickersFilter(e.target.value)}
                    />
                  </div>
                </div>
              )}

              <div className="form-group">
                <div className="checkbox-group">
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
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(3, 1fr)",
                    gap: "0.65rem",
                    marginTop: "0.5rem",
                  }}
                >
                  <div className="stat-box">
                    <label>Training Period</label>
                    <input
                      type="date"
                      value={trainStartDate}
                      onChange={(e) => setTrainStartDate(e.target.value)}
                      style={{ marginBottom: "0.4rem" }}
                    />
                    <input
                      type="date"
                      value={trainEndDate}
                      onChange={(e) => setTrainEndDate(e.target.value)}
                    />
                  </div>
                  <div className="stat-box">
                    <label>Validation Period</label>
                    <input
                      type="date"
                      value={valStartDate}
                      onChange={(e) => setValStartDate(e.target.value)}
                      style={{ marginBottom: "0.4rem" }}
                    />
                    <input
                      type="date"
                      value={valEndDate}
                      onChange={(e) => setValEndDate(e.target.value)}
                    />
                  </div>
                  <div className="stat-box">
                    <label>Held-Out Test Period</label>
                    <input
                      type="date"
                      value={testStartDate}
                      onChange={(e) => setTestStartDate(e.target.value)}
                      style={{ marginBottom: "0.4rem" }}
                    />
                    <input
                      type="date"
                      value={testEndDate}
                      onChange={(e) => setTestEndDate(e.target.value)}
                    />
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ==================== PAGE 3: STOCKS, PRICES & INDICATORS ==================== */}
      {activePage === "data" && (
        <div className="workspace workspace-split-wide">
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                Stocks, Prices &amp; Indicators API Console
              </div>
              <span className="muted">Hover any button for details</span>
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
                        title="POST /stocks/fetch — Publishes an MQTT request to YfinanceService to fetch company profiles (ticker, name, sector, market) for all listings not yet in PostgreSQL"
                      >
                        Fetch Missing Stocks
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Fetch company profiles and metadata for all missing tickers from Yfinance into the <code>stocks</code> table.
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
                        title="POST /stocks/prices — Publishes an MQTT job to YfinanceService to download full historical daily OHLCV prices for all stocks in the database"
                      >
                        Pull All Prices
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Download full daily OHLCV price history for all registered stocks into <code>stock_prices</code>.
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
                        title="POST /stocks/prices/with-records — Incrementally pulls only the newest missing daily OHLCV bars for stocks that already have historical price rows in PostgreSQL"
                      >
                        Update Existing Prices
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Incremental sync: fetch only recent missing sessions for stocks that already have price history.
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
                <div className="form-group" style={{ marginBottom: "0.55rem" }}>
                  <input
                    type="text"
                    list="tickerList"
                    placeholder="Enter Target Ticker (e.g. MAIR or CDR.WA)"
                    value={singleFetchTicker}
                    onChange={(e) => setSingleFetchTicker(e.target.value)}
                    title="Specify the ticker symbol used by the single-ticker endpoints below"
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
                        title="GET /stocks/{ticker} — Triggers an immediate Yfinance MQTT fetch for this specific ticker symbol"
                      >
                        Fetch Ticker via MQTT
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Request YfinanceService to fetch or refresh metadata for{" "}
                      <code>
                        {singleFetchTicker.trim() ||
                          tickerInput.trim() ||
                          tickersList[0] ||
                          "{ticker}"}
                      </code>
                      .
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
                        title="GET /stocks/ticker/{ticker} — Queries PostgreSQL directly and returns the stored stock metadata row (stock_id, ticker, name, sector, market)"
                      >
                        Inspect DB Record
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Read the stored PostgreSQL record from <code>stocks</code> for{" "}
                      <code>
                        {singleFetchTicker.trim() ||
                          tickerInput.trim() ||
                          tickersList[0] ||
                          "{ticker}"}
                      </code>
                      .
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
                        title="POST /stocks/indicators/calculate — Publishes an MQTT job to IndicatorService to compute RSI, MACD, Bollinger Bands, SMA, EMA, ATR, and OBV for all stocks with price history"
                      >
                        Calculate Indicators
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Compute technical indicators (RSI, MACD, Bollinger, EMA/SMA, ATR, OBV) via IndicatorService.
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
                        title="POST /stocks/prices/indicators — Triggers full price-to-indicator pipeline synchronization across all stocks in PostgreSQL"
                      >
                        Sync Price Indicators
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Trigger batch technical indicator recalculation across all price series in <code>stock_prices</code>.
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
                        title="GET /stocks/prices/indicators/continuity — Audits all stocks in PostgreSQL to verify whether their price and indicator dates are continuous without missing gaps"
                      >
                        Check All Continuity
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Audit all tickers for missing trading session dates between <code>stock_prices</code> and <code>technical_indicators</code>.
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
                        title="GET /stocks/prices/indicators/continuity/{ticker} — Checks date continuity for the target ticker specified in Section 2"
                      >
                        Check Ticker Continuity
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Check session date continuity specifically for{" "}
                      <code>
                        {continuityTicker.trim() ||
                          singleFetchTicker.trim() ||
                          tickerInput.trim() ||
                          tickersList[0] ||
                          "{ticker}"}
                      </code>
                      .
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
                        title="GET /stocks — Returns the list of all stock records stored in the PostgreSQL stocks table"
                      >
                        List All Stocks
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Retrieve all company rows from the <code>stocks</code> table.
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
                        title="GET /stocks/tickers — Returns a compact JSON array of all ticker symbols registered in PostgreSQL"
                      >
                        List All Tickers
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Retrieve a flat list of all ticker symbols in the database.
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
                        title="GET /stocks/names — Returns a JSON mapping of every ticker symbol to its full company name"
                      >
                        Ticker → Name Map
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Retrieve the dictionary mapping each ticker to its company name.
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
                            width: "82px",
                            padding: "0.22rem 0.45rem",
                            fontSize: "0.74rem",
                          }}
                          title="Enter the numeric stock_id to inspect its OHLCV price history"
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
                          title="GET /stocks/prices/{stockId} — Returns all historical daily OHLCV price rows for the specified numeric stock_id"
                        >
                          View Prices by ID
                        </button>
                      </div>
                    </div>
                    <div className="endpoint-desc">
                      Fetch historical daily OHLCV rows for <code>stock_id={priceLookupStockId || "1"}</code>.
                    </div>
                  </div>

                  <div className="endpoint-card">
                    <div className="endpoint-card-top">
                      <div className="endpoint-route-row">
                        <span className="http-badge http-get">GET</span>
                        <span className="endpoint-path">/stocks/prices</span>
                      </div>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          callStockPipelineEndpoint(
                            "GET",
                            "/stocks/prices",
                            "Fetch all stock price records from PostgreSQL"
                          )
                        }
                        title="GET /stocks/prices — Returns all historical price records across the entire stock_prices table (can be large)"
                      >
                        Dump All Prices
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Fetch the complete <code>stock_prices</code> table payload from PostgreSQL.
                    </div>
                  </div>
                </div>
              </div>

              {/* SECTION E: DANGER ZONE / DESTRUCTIVE TABLE MAINTENANCE */}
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
                    5. Danger Zone — Table Maintenance (Requires &quot;im sure&quot;)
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
                            description: "Clear all rows from stock_prices table",
                            label: "DELETE /stocks/prices/clear (All Price History)",
                          });
                          setDeleteConfirmText("");
                        }}
                        title="DELETE /stocks/prices/clear — Permanently deletes all historical OHLCV price rows from PostgreSQL. Requires typing 'im sure' to confirm."
                      >
                        Clear Price History...
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Permanently remove all OHLCV price records from the <code>stock_prices</code> table.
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
                            description: "Delete all stocks and cascade-clear records",
                            label: "DELETE /stocks (All Stocks & Cascaded Data)",
                          });
                          setDeleteConfirmText("");
                        }}
                        title="DELETE /stocks — Permanently deletes all stock records from the PostgreSQL stocks table. Requires typing 'im sure' to confirm."
                      >
                        Delete All Stocks...
                      </button>
                    </div>
                    <div className="endpoint-desc">
                      Permanently remove all company records from the <code>stocks</code> table.
                    </div>
                  </div>
                </div>

                {pendingDeleteAction && (
                  <div className="delete-confirm-box">
                    <div className="delete-confirm-title">
                      ⚠ Confirm Destructive Action: {pendingDeleteAction.label}
                    </div>
                    <div className="endpoint-desc" style={{ color: "#fecaca" }}>
                      To prevent accidental data loss, please type{" "}
                      <code>im sure</code> below to unlock the delete button:
                    </div>
                    <input
                      type="text"
                      placeholder='Type "im sure" to confirm...'
                      value={deleteConfirmText}
                      onChange={(e) => setDeleteConfirmText(e.target.value)}
                      autoFocus
                      title="Type 'im sure' (or 'i'm sure') to enable the Confirm Delete button"
                    />
                    <div className="btn-group">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          setPendingDeleteAction(null);
                          setDeleteConfirmText("");
                        }}
                        title="Cancel and abort this delete operation"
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
                        title="Execute the confirmed DELETE request against PostgreSQL"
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
                    title="Clear the JSON inspector output panel"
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

      {/* ==================== PAGE 4: LIVE LOGS & RAW JSON ==================== */}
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
                  title="View live timestamped execution logs and MQTT progress events"
                >
                  &gt;_ Live Execution &amp; MQTT Telemetry Logs ({logs.length})
                </button>
                <button
                  className={`sub-tab-btn ${
                    logsSubTab === "json" ? "active" : ""
                  }`}
                  onClick={() => setLogsSubTab("json")}
                  title="Inspect the full raw JSON payload received on MQTT topic model/result"
                >
                  Raw MQTT Response JSON (model/result)
                </button>
              </div>

              <div style={{ display: "flex", gap: "0.45rem", alignItems: "center" }}>
                <label
                  className="chip-label"
                  title="Automatically scroll to the newest log line as events arrive"
                >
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
                  title="Fetch recent activity logs and progress status from DBAccessService (GET /models/progress)"
                >
                  Sync Server Logs
                </button>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    setLogs([]);
                    addLog("INFO", "NextJS-UI", "Log console cleared.");
                  }}
                  title="Clear all log entries currently shown in the browser console"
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
