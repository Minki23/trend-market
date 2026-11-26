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

const API_BASE = "/api/backend";

export default function HomePage() {
  const [stockIdInput, setStockIdInput] = useState<string>("");
  const [tickerInput, setTickerInput] = useState<string>("");
  const [tickersList, setTickersList] = useState<string[]>([]);
  const [selectedHorizons, setSelectedHorizons] = useState<number[]>([1, 2]);
  const [selectedModel, setSelectedModel] = useState<string>("xgboost");
  const [thresholdsInput, setThresholdsInput] = useState<string>(
    "-0.05, -0.02, 0.02, 0.05"
  );
  const [customCategoriesMap, setCustomCategoriesMap] = useState<
    Record<string, string> | undefined
  >(undefined);

  // Training & Testing Dataframe Selection State
  const [datasetSource, setDatasetSource] = useState<string>("database_full");
  const [availableDataframes, setAvailableDataframes] = useState<any[]>([
    {
      key: "database_full",
      label: "PostgreSQL — Whole Dataset (All Stocks)",
      type: "database",
    },
    {
      key: "database_subset",
      label: "PostgreSQL — Filtered Subset (Max Stocks / Selected Tickers / Date Range)",
      type: "database",
    },
    {
      key: "dataset.parquet",
      label: "Cached Parquet — Full Engineered Dataset (dataset.parquet)",
      type: "parquet",
    },
    {
      key: "train.parquet",
      label: "Cached Parquet — Training Split (train.parquet)",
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
  const [useCustomDateSplits, setUseCustomDateSplits] = useState<boolean>(false);
  const [tuneHyperparams, setTuneHyperparams] = useState<boolean>(true);
  const [waitForTrainCompletion, setWaitForTrainCompletion] =
    useState<boolean>(false);

  // Stocks, Prices & Indicators Data Pipeline State
  const [singleFetchTicker, setSingleFetchTicker] = useState<string>("");
  const [continuityTicker, setContinuityTicker] = useState<string>("");
  const [priceLookupStockId, setPriceLookupStockId] = useState<string>("1");
  const [dataInspectorTitle, setDataInspectorTitle] = useState<string>(
    "Database Stocks, Prices & Indicators Inspector"
  );
  const [dataInspectorPayload, setDataInspectorPayload] = useState<any>(null);

  const [percent, setPercent] = useState<number>(0);
  const [progressState, setProgressState] = useState<
    "idle" | "running" | "completed" | "error"
  >("idle");
  const [statusHtml, setStatusHtml] = useState<string>(
    "Ready. Select a stock and click <strong>Send Predict Msg</strong> or <strong>Compare All Methods</strong>."
  );
  const [elapsedSecStr, setElapsedSecStr] = useState<string>("0.0s");

  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [autoScrollLogs, setAutoScrollLogs] = useState<boolean>(true);
  const [activeTab, setActiveTab] = useState<string>("2d");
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
  }, [logs, autoScrollLogs]);

  useEffect(() => {
    addLog(
      "INFO",
      "NextJS-UI",
      "TrendMarket Next.js Prediction & Multi-Model Comparison Console initialized."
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
            "Waiting for ModelService to query PostgreSQL price & indicator history...",
            "running"
          );
          addLog(
            "INFO",
            "ModelService",
            `Querying PostgreSQL historical prices & technical indicators for horizons ${JSON.stringify(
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
            "Computing return windows, rolling volatility, RSI/MACD/Bollinger ratios, and lag features (1..20d)..."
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
              `Running inference & category assignment [${mIdx + 1}/${
                methodsToTrace.length
              }]: <code>${mKey}</code> across horizons ${horizons
                .map((h) => h + "d")
                .join(", ")}...`,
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
      const resp = await fetch(`${API_BASE}/stocks/tickers`);
      if (!resp.ok) return;
      const tickers: string[] = await resp.json();
      setTickersList(tickers.slice(0, 600));
      if (tickers.length > 0 && !tickerInput && !stockIdInput) {
        setTickerInput(tickers[0]);
      }
      addLog(
        "INFO",
        "DBAccessService",
        `Loaded ${tickers.length} stock tickers from PostgreSQL for autocomplete.`
      );
    } catch {
      // ignore if container is starting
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
    if (tickerInput.trim()) {
      payload.ticker = tickerInput.trim();
    } else if (stockIdInput.trim()) {
      payload.stock_id = parseInt(stockIdInput.trim(), 10);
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
          data.error || data.message || "Check Raw JSON tab"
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
      for (const s of data.stocks) {
        const hKeys = Object.keys(s.horizons || {});
        for (const hk of hKeys) {
          const hInfo = s.horizons[hk];
          const c = hInfo.consensus || {};
          const best = c.best_ranked_model_pick;
          addLog(
            "SUCCESS",
            `Result-${hk}`,
            `stock_id=${s.stock_id} (${s.datetime}) | Methods=${
              hInfo.methods_count
            } | Majority Category=${c.majority_vote_category_label} (${(
              (c.category_agreement_ratio || 0) * 100
            ).toFixed(0)}% agree) | Mean Return=${
              c.mean_predicted_return_pct
            } | Best Pick=${
              best
                ? `${best.model_name} (${best.predicted_return_pct}, Cat ${best.predicted_category})`
                : "N/A"
            }`
          );
        }
      }
    }

    const availHorizons: string[] = (data.horizons || [1, 2]).map(
      (h: number) => `${h}d`
    );
    if (
      !availHorizons.includes(activeTab) &&
      activeTab !== "leaderboard" &&
      activeTab !== "raw"
    ) {
      setActiveTab(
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

  const runSingleOrSelectedPrediction = async () => {
    if (selectedModel === "all") {
      return runCompareAllMethods();
    }
    const payload = buildRequestPayload(selectedModel);
    const targetLabel = payload.ticker
      ? `ticker=${payload.ticker}`
      : `stock_id=${payload.stock_id}`;
    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/predict -> MQTT topic 'model/predict' (${targetLabel}, model='${selectedModel}', horizons=${JSON.stringify(
        payload.horizons
      )}, thresholds=${JSON.stringify(payload.thresholds)})`
    );
    startOperationProgress(
      `Predicting with <strong>${selectedModel}</strong>`,
      selectedModel,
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

  const runCompareAllMethods = async () => {
    const payload = buildRequestPayload("all");
    const targetLabel = payload.ticker
      ? `ticker=${payload.ticker}`
      : `stock_id=${payload.stock_id}`;
    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/compare -> MQTT topic 'model/compare' (${targetLabel}, ALL 29 methods, horizons=${JSON.stringify(
        payload.horizons
      )})`
    );
    startOperationProgress(
      "Comparing ALL 29 Regression & Classification Methods",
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
      `POST /models/config -> MQTT topic 'model/config' (thresholds=${JSON.stringify(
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
          `Thresholds updated on ModelService: ${JSON.stringify(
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
            data.error || data.message || "Check raw JSON"
          }`,
          data.elapsed_sec
        );
      }
    } catch (err: any) {
      addLog(
        "ERROR",
        "HTTP-Err",
        `Failed to update thresholds: ${err.message}`
      );
      stopOperationProgress(
        false,
        `Failed to update thresholds: ${err.message}`
      );
    }
  };

  const loadConfig = async () => {
    addLog(
      "INFO",
      "HTTP-Out",
      "GET /models/config -> Querying active ModelService configuration via MQTT..."
    );
    startOperationProgress(
      "Loading ModelService Configuration",
      "config",
      [1, 2]
    );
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
          `Loaded config (default_horizon=${
            data.default_horizon
          }d, ${regCount} regression models, ${clfCount} classification models, thresholds=${JSON.stringify(
            data.classification.thresholds
          )})`
        );
        stopOperationProgress(
          true,
          `Loaded configuration from ModelService (default horizon=${data.default_horizon}d, ${data.classification.num_categories} categories).`,
          data.elapsed_sec
        );
      } else {
        addLog(
          "WARN",
          "MQTT-In",
          `Config response status=${data.status}: ${
            data.message || data.error || ""
          }`
        );
        stopOperationProgress(
          false,
          `ModelService config status: ${data.status || "unknown"} — ${
            data.message || data.error || ""
          }`
        );
      }
    } catch (err: any) {
      addLog(
        "ERROR",
        "HTTP-Err",
        `Could not reach DBAccessService /models/config: ${err.message}`
      );
      stopOperationProgress(
        false,
        `Could not reach DBAccessService /models/config: ${err.message}`
      );
    }
  };

  const fetchLatestResult = async () => {
    addLog(
      "INFO",
      "HTTP-Out",
      "GET /models/result/latest -> Fetching most recent cached MQTT reply..."
    );
    try {
      const resp = await fetch(`${API_BASE}/models/result/latest`);
      const data = await resp.json();
      if (data && Object.keys(data).length > 0) {
        addLog(
          "SUCCESS",
          "Cache",
          `Loaded cached result (request_id=${data.request_id}, action=${data.action})`
        );
        handleApiResponse(data);
      } else {
        addLog("INFO", "Cache", "No cached MQTT result in DBAccessService yet.");
        updateProgress(
          0,
          "No cached MQTT result in DBAccessService yet.",
          "completed"
        );
      }
    } catch (err: any) {
      addLog(
        "ERROR",
        "HTTP-Err",
        `Error fetching latest result: ${err.message}`
      );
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
        ? `PostgreSQL Subset (max_stocks=${
            trainPayload.max_stocks || "ALL"
          }, tickers=${trainPayload.tickers?.length || "ALL"})`
        : `Parquet Dataframe (${datasetSource})`;

    addLog(
      "INFO",
      "HTTP-Out",
      `POST /models/train -> Dispatching training job on [${scopeDesc}] for horizons=${JSON.stringify(
        selectedHorizons
      )}${
        useCustomDateSplits
          ? ` | Train: ${trainStartDate}..${trainEndDate}, Val: ${valStartDate}..${valEndDate}, Test: ${testStartDate}..${testEndDate}`
          : ` | Walk-Forward (${trainingYears}y window)`
      }...`
    );

    startOperationProgress(
      `Training Models on <strong>${scopeDesc}</strong> (Horizons ${JSON.stringify(
        selectedHorizons
      )})`,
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
            `Finished training ${hVal.models_evaluated} models on [${scopeDesc}] | Best: ${hVal.best_model_name} (score=${hVal.best_selection_score})`
          );
        }
        setLatestResponse({ ...data, leaderboard: lbMap });
        setActiveTab("leaderboard");
        stopOperationProgress(
          true,
          `Completed training on <strong>${scopeDesc}</strong> in ${data.elapsed_sec}s. Displaying Validation & Test Leaderboard.`,
          data.elapsed_sec
        );
      } else {
        addLog(
          "SUCCESS",
          "MQTT-Out",
          `Training job accepted (request_id=${data.request_id}, source=${datasetSource}): ${
            data.message || "Running in background."
          }`
        );
        stopOperationProgress(
          true,
          `Training job dispatched on <strong>${scopeDesc}</strong> (${data.status}): ${
            data.message || "ModelService is training in background. Watch live logs below."
          }`
        );
      }
    } catch (err: any) {
      addLog(
        "ERROR",
        "HTTP-Err",
        `Failed to dispatch training: ${err.message}`
      );
      stopOperationProgress(
        false,
        `Failed to dispatch training: ${err.message}`
      );
    }
  };

  const triggerIndicatorCalculation = async (
    endpoint = "/stocks/indicators/calculate"
  ) => {
    addLog(
      "INFO",
      "HTTP-Out",
      `POST ${endpoint} -> Starting technical indicator calculation across stocks...`
    );
    updateProgress(
      35,
      `Triggering technical indicator calculation (<code>POST ${endpoint}</code>)...`,
      "running"
    );
    try {
      const resp = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
      });
      const data = await resp.json();
      setDataInspectorTitle(`POST ${endpoint}`);
      setDataInspectorPayload(data);
      addLog(
        "SUCCESS",
        "IndicatorSvc",
        `Indicator calculation status='${data.status}': ${data.message}`
      );
      updateProgress(
        100,
        `Indicator calculation: <strong>${data.status}</strong> — ${data.message}`,
        "completed"
      );
    } catch (err: any) {
      addLog(
        "ERROR",
        "IndicatorSvc",
        `Indicator trigger failed: ${err.message}`
      );
      updateProgress(
        100,
        `Indicator trigger failed: ${err.message}`,
        "error"
      );
    }
  };

  // --- Stocks, Prices & Indicators Endpoints Handlers ---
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
        ? `Returned ${parsed.length} record(s)`
        : typeof parsed === "object" && parsed !== null
        ? `Returned object (${Object.keys(parsed).length} keys)`
        : `Result: ${String(parsed)}`;

      addLog(
        resp.ok ? "SUCCESS" : "ERROR",
        "DBAccess-API",
        `${method} ${path} [${resp.status}] -> ${summaryInfo}`
      );
      updateProgress(
        100,
        `Completed <code>${method} ${path}</code> (${summaryInfo}). View details in the <strong>Stocks / Prices / Indicators Data</strong> tab.`,
        resp.ok ? "completed" : "error"
      );
      setActiveTab("data_inspector");
    } catch (err: any) {
      addLog("ERROR", "HTTP-Err", `${method} ${path} failed: ${err.message}`);
      updateProgress(100, `${method} ${path} failed: ${err.message}`, "error");
    }
  };

  // Computed data for UI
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

  const availableHorizonKeys: string[] = (
    latestResponse?.horizons || [2, 1]
  )
    .map((h: number) => `${h}d`)
    .sort((a: string, b: string) => parseInt(b, 10) - parseInt(a, 10));

  const currentStock = latestResponse?.stocks?.[0];
  const currentHorizonData = currentStock?.horizons?.[activeTab];
  const consensus = currentHorizonData?.consensus || {};
  const methodsList: any[] = currentHorizonData?.predictions_by_method || [];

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

  const fmtPct = (v: any) =>
    v !== null && v !== undefined ? `${(Number(v) * 100).toFixed(1)}%` : "—";
  const fmtNum = (v: any) =>
    v !== null && v !== undefined ? Number(v).toFixed(4) : "—";

  const stepThresholds = [2, 15, 30, 50, 98];
  const getStepClass = (idx: number) => {
    if (percent >= 100 || percent > stepThresholds[idx] + 20) return "step-item done";
    if (percent >= stepThresholds[idx]) return "step-item active";
    return "step-item";
  };

  return (
    <>
      <header>
        <div className="brand">
          <span className="brand-badge">TM</span>
          <div>
            <h1>TrendMarket Next.js Prediction &amp; Model Comparison Console</h1>
            <p>
              2-Day Ahead Forecasting (t+1 &amp; t+2) • Configurable Return
              Categories (1..5) • 29 Regression &amp; Classification Methods via
              MQTT
            </p>
          </div>
        </div>
        <div className="header-actions">
          <button className="btn btn-secondary" onClick={loadConfig}>
            Refresh Config
          </button>
          <button className="btn btn-secondary" onClick={fetchLatestResult}>
            Latest MQTT Reply
          </button>
          <button
            className="btn btn-secondary"
            onClick={() =>
              triggerIndicatorCalculation("/stocks/indicators/calculate")
            }
          >
            Calculate DB Indicators
          </button>
          <button className="btn btn-purple" onClick={triggerTraining}>
            Train All Models (MQTT)
          </button>
        </div>
      </header>

      <div className="container">
        {/* Left Sidebar Controls */}
        <aside>
          <div className="card">
            <div className="card-header">
              <div className="card-title">1. Predict or Compare Methods</div>
            </div>

            <div className="form-group">
              <label htmlFor="stockIdInput">Stock ID or Ticker</label>
              <div className="row-2">
                <input
                  type="number"
                  id="stockIdInput"
                  placeholder="Stock ID (e.g. 101)"
                  value={stockIdInput}
                  onChange={(e) => setStockIdInput(e.target.value)}
                />
                <input
                  type="text"
                  id="tickerInput"
                  list="tickerList"
                  placeholder="Or Ticker (e.g. CDR.WA)"
                  value={tickerInput}
                  onChange={(e) => setTickerInput(e.target.value)}
                />
                <datalist id="tickerList">
                  {tickersList.map((t) => (
                    <option key={t} value={t} />
                  ))}
                </datalist>
              </div>
              <p className="muted" style={{ marginTop: "0.25rem" }}>
                Provide either numeric Stock ID or select a Ticker from DB.
              </p>
            </div>

            <div className="form-group">
              <label>Prediction Horizons (Days Ahead)</label>
              <div className="checkbox-group">
                {[
                  { h: 1, label: "1d (t+1)" },
                  { h: 2, label: "2d (t+2)" },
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
              <label htmlFor="modelSelect">Prediction Method</label>
              <select
                id="modelSelect"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
              >
                <option value="all">
                  ★ Compare ALL 29 Methods (Consensus + Leaderboard)
                </option>
                <optgroup label="Gradient Boosting & Tree Regressors (Continuous + Category)">
                  <option value="xgboost">XGBoost Regressor</option>
                  <option value="lightgbm">LightGBM Regressor</option>
                  <option value="catboost">CatBoost Regressor</option>
                  <option value="hist_gradient_boosting">
                    HistGradientBoosting Regressor
                  </option>
                  <option value="random_forest">Random Forest Regressor</option>
                  <option value="extra_trees">Extra Trees Regressor</option>
                  <option value="voting_regressor">
                    Voting Ensemble Regressor
                  </option>
                  <option value="mlp_regressor">
                    MLP Neural Network Regressor
                  </option>
                </optgroup>
                <optgroup label="Linear & Regularized Regressors">
                  <option value="ridge">Ridge Regression (L2)</option>
                  <option value="lasso">Lasso Regression (L1)</option>
                  <option value="elastic_net">
                    ElasticNet Regression (L1+L2)
                  </option>
                  <option value="linear_regression">
                    Linear Regression (OLS)
                  </option>
                  <option value="bayesian_ridge">Bayesian Ridge</option>
                  <option value="huber">Huber Robust Regressor</option>
                  <option value="sgd_regressor">SGD Regressor</option>
                </optgroup>
                <optgroup label="Heuristic Baselines">
                  <option value="momentum_baseline">
                    Momentum Trend Baseline
                  </option>
                  <option value="mean_reversion_baseline">
                    RSI/Bollinger Mean-Reversion Baseline
                  </option>
                  <option value="dummy">Zero Return Baseline (0%)</option>
                </optgroup>
                <optgroup label="Native Multi-Class Classifiers (Direct Category 1..K + Probabilities)">
                  <option value="xgboost_clf">
                    XGBoost Multi-Class Classifier
                  </option>
                  <option value="lightgbm_clf">
                    LightGBM Multi-Class Classifier
                  </option>
                  <option value="catboost_clf">
                    CatBoost Multi-Class Classifier
                  </option>
                  <option value="hist_gradient_boosting_clf">
                    HistGradientBoosting Classifier
                  </option>
                  <option value="random_forest_clf">
                    Random Forest Classifier
                  </option>
                  <option value="extra_trees_clf">Extra Trees Classifier</option>
                  <option value="logistic_regression">
                    Logistic Regression Classifier
                  </option>
                  <option value="sgd_classifier">SGD Linear Classifier</option>
                  <option value="mlp_classifier">
                    MLP Neural Network Classifier
                  </option>
                  <option value="voting_classifier">
                    Soft-Voting Ensemble Classifier
                  </option>
                  <option value="dummy_classifier">
                    Prior Dummy Classifier
                  </option>
                </optgroup>
              </select>
            </div>

            <div className="btn-group">
              <button
                className="btn btn-primary"
                onClick={runSingleOrSelectedPrediction}
              >
                Send Predict Msg
              </button>
              <button
                className="btn btn-purple"
                onClick={runCompareAllMethods}
              >
                Compare All Methods
              </button>
            </div>
          </div>

          {/* Category Thresholds Configuration */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">2. Category Split Thresholds</div>
            </div>
            <div className="form-group">
              <label htmlFor="thresholdsInput">
                Thresholds (Comma-separated % or Decimals)
              </label>
              <input
                type="text"
                id="thresholdsInput"
                value={thresholdsInput}
                onChange={(e) => {
                  setThresholdsInput(e.target.value);
                  setCustomCategoriesMap(undefined);
                }}
              />
              <p className="muted" style={{ marginTop: "0.3rem" }}>
                Accepts decimals (<code>-0.05, -0.02, 0.02, 0.05</code>) or
                percentages (<code>-5, -2, 2, 5</code>).
              </p>
            </div>

            <div className="btn-group">
              <button
                className="btn btn-secondary"
                onClick={() => {
                  setCustomCategoriesMap(undefined);
                  addLog(
                    "INFO",
                    "NextJS-UI",
                    `Previewed ${numCategories} category bins for thresholds ${JSON.stringify(
                      parsedThresholds
                    )}`
                  );
                }}
              >
                Preview Bins
              </button>
              <button className="btn btn-primary" onClick={saveThresholdsViaMqtt}>
                Update via MQTT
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

          {/* 3. Training & Testing Dataframe Selection */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                3. Train &amp; Test Dataframe Selection
              </div>
            </div>

            <div className="form-group">
              <label htmlFor="datasetSourceSelect">
                Select Dataframe / Dataset Source
              </label>
              <select
                id="datasetSourceSelect"
                value={datasetSource}
                onChange={(e) => setDatasetSource(e.target.value)}
              >
                {availableDataframes.map((df) => (
                  <option key={df.key} value={df.key}>
                    {df.label}
                  </option>
                ))}
              </select>
              <p className="muted" style={{ marginTop: "0.25rem" }}>
                Choose <strong>Whole Dataset (All Stocks)</strong> to stream and
                train on every stock in PostgreSQL, or pick an existing Parquet
                dataframe / subset.
              </p>
            </div>

            {datasetSource === "database_subset" && (
              <>
                <div className="form-group">
                  <label htmlFor="maxStocksTrainInput">
                    Max Stocks Limit (Leave empty for ALL stocks)
                  </label>
                  <input
                    type="number"
                    id="maxStocksTrainInput"
                    placeholder="e.g. 200 (or empty for all stocks)"
                    value={maxStocksTrain}
                    onChange={(e) => setMaxStocksTrain(e.target.value)}
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="trainTickersFilterInput">
                    Or Specific Tickers (Comma-separated, optional)
                  </label>
                  <input
                    type="text"
                    id="trainTickersFilterInput"
                    placeholder="e.g. CDR.WA, PKO.WA, PZU.WA"
                    value={trainTickersFilter}
                    onChange={(e) => setTrainTickersFilter(e.target.value)}
                  />
                </div>
              </>
            )}

            <div className="form-group">
              <label htmlFor="trainingYearsSelect">
                Walk-Forward Training Window
              </label>
              <select
                id="trainingYearsSelect"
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

            <div className="form-group">
              <label className="chip-label" style={{ width: "100%" }}>
                <input
                  type="checkbox"
                  checked={useCustomDateSplits}
                  onChange={(e) => setUseCustomDateSplits(e.target.checked)}
                />{" "}
                Customize Train / Validation / Test Date Splits
              </label>
            </div>

            {useCustomDateSplits && (
              <>
                <div className="form-group">
                  <label>Training Period (Start &rarr; End)</label>
                  <div className="row-2">
                    <input
                      type="date"
                      value={trainStartDate}
                      onChange={(e) => setTrainStartDate(e.target.value)}
                    />
                    <input
                      type="date"
                      value={trainEndDate}
                      onChange={(e) => setTrainEndDate(e.target.value)}
                    />
                  </div>
                </div>
                <div className="form-group">
                  <label>Validation Period (Start &rarr; End)</label>
                  <div className="row-2">
                    <input
                      type="date"
                      value={valStartDate}
                      onChange={(e) => setValStartDate(e.target.value)}
                    />
                    <input
                      type="date"
                      value={valEndDate}
                      onChange={(e) => setValEndDate(e.target.value)}
                    />
                  </div>
                </div>
                <div className="form-group">
                  <label>Held-Out Test Period (Start &rarr; End)</label>
                  <div className="row-2">
                    <input
                      type="date"
                      value={testStartDate}
                      onChange={(e) => setTestStartDate(e.target.value)}
                    />
                    <input
                      type="date"
                      value={testEndDate}
                      onChange={(e) => setTestEndDate(e.target.value)}
                    />
                  </div>
                </div>
              </>
            )}

            <div className="form-group">
              <div className="checkbox-group">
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

            <button
              className="btn btn-purple"
              style={{ width: "100%" }}
              onClick={triggerTraining}
            >
              Train &amp; Evaluate on Selected Dataframe
            </button>
          </div>

          {/* 4. Data Collection, Stock Prices & Indicators Pipeline */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                4. Stocks, Prices &amp; Indicators Endpoints
              </div>
            </div>

            {/* Fetch & Pull via Yfinance MQTT */}
            <div className="form-group">
              <label>A. Fetch Stocks &amp; Pull Prices (Yfinance MQTT)</label>
              <div className="btn-group">
                <button
                  className="btn btn-primary btn-sm"
                  onClick={() =>
                    callStockPipelineEndpoint(
                      "POST",
                      "/stocks/fetch",
                      "Fetch all missing stocks from Yfinance API"
                    )
                  }
                >
                  POST /stocks/fetch (All)
                </button>
                <button
                  className="btn btn-primary btn-sm"
                  onClick={() =>
                    callStockPipelineEndpoint(
                      "POST",
                      "/stocks/prices",
                      "Pull historical prices for all stocks"
                    )
                  }
                >
                  POST /stocks/prices (All)
                </button>
              </div>
              <button
                className="btn btn-secondary btn-sm"
                style={{ width: "100%", marginTop: "0.45rem" }}
                onClick={() =>
                  callStockPipelineEndpoint(
                    "POST",
                    "/stocks/prices/with-records",
                    "Pull incremental prices for stocks that already have price records"
                  )
                }
              >
                POST /stocks/prices/with-records (Incremental Pull)
              </button>
            </div>

            {/* Single Ticker Fetch or Lookup */}
            <div className="form-group">
              <label>B. Single Ticker API Fetch / DB Lookup</label>
              <div className="row-2">
                <input
                  type="text"
                  list="tickerList"
                  placeholder="Ticker (e.g. CDR.WA)"
                  value={singleFetchTicker}
                  onChange={(e) => setSingleFetchTicker(e.target.value)}
                />
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    const t = singleFetchTicker.trim() || "CDR.WA";
                    callStockPipelineEndpoint(
                      "GET",
                      `/stocks/${encodeURIComponent(t)}`,
                      `Trigger MQTT fetch for ticker ${t}`
                    );
                  }}
                >
                  GET /stocks/&#123;ticker&#125;
                </button>
              </div>
              <button
                className="btn btn-secondary btn-sm"
                style={{ width: "100%", marginTop: "0.45rem" }}
                onClick={() => {
                  const t = singleFetchTicker.trim() || "CDR.WA";
                  callStockPipelineEndpoint(
                    "GET",
                    `/stocks/ticker/${encodeURIComponent(t)}`,
                    `Inspect stock metadata from DB for ${t}`
                  );
                }}
              >
                GET /stocks/ticker/&#123;ticker&#125; (View DB Stock Record)
              </button>
            </div>

            {/* Technical Indicators Calculation & Continuity */}
            <div className="form-group">
              <label>C. Technical Indicators &amp; Date Continuity</label>
              <div className="btn-group">
                <button
                  className="btn btn-purple btn-sm"
                  onClick={() =>
                    triggerIndicatorCalculation("/stocks/indicators/calculate")
                  }
                >
                  POST /indicators/calculate
                </button>
                <button
                  className="btn btn-purple btn-sm"
                  onClick={() =>
                    triggerIndicatorCalculation("/stocks/prices/indicators")
                  }
                >
                  POST /prices/indicators
                </button>
              </div>
              <button
                className="btn btn-secondary btn-sm"
                style={{ width: "100%", marginTop: "0.45rem" }}
                onClick={() =>
                  callStockPipelineEndpoint(
                    "GET",
                    "/stocks/prices/indicators/continuity",
                    "Check latest indicator date continuity across all tickers"
                  )
                }
              >
                GET /stocks/prices/indicators/continuity (All Tickers)
              </button>
              <div className="row-2" style={{ marginTop: "0.45rem" }}>
                <input
                  type="text"
                  list="tickerList"
                  placeholder="Ticker continuity"
                  value={continuityTicker}
                  onChange={(e) => setContinuityTicker(e.target.value)}
                />
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    const t =
                      continuityTicker.trim() ||
                      singleFetchTicker.trim() ||
                      "CDR.WA";
                    callStockPipelineEndpoint(
                      "GET",
                      `/stocks/prices/indicators/continuity/${encodeURIComponent(
                        t
                      )}`,
                      `Check indicator date continuity for ${t}`
                    );
                  }}
                >
                  Check Ticker Continuity
                </button>
              </div>
            </div>

            {/* Database Inspection: Stocks & Prices */}
            <div className="form-group">
              <label>D. Inspect Database Stocks &amp; Historical Prices</label>
              <div className="btn-group">
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    callStockPipelineEndpoint(
                      "GET",
                      "/stocks",
                      "Fetch all stocks from PostgreSQL"
                    )
                  }
                >
                  GET /stocks
                </button>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    callStockPipelineEndpoint(
                      "GET",
                      "/stocks/tickers",
                      "Fetch all stock tickers from PostgreSQL"
                    )
                  }
                >
                  GET /stocks/tickers
                </button>
              </div>
              <div className="btn-group" style={{ marginTop: "0.45rem" }}>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    callStockPipelineEndpoint(
                      "GET",
                      "/stocks/names",
                      "Fetch ticker -> company name map from PostgreSQL"
                    )
                  }
                >
                  GET /stocks/names
                </button>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    callStockPipelineEndpoint(
                      "GET",
                      "/stocks/prices",
                      "Fetch all stock prices from PostgreSQL"
                    )
                  }
                >
                  GET /stocks/prices
                </button>
              </div>
              <div className="row-2" style={{ marginTop: "0.45rem" }}>
                <input
                  type="number"
                  placeholder="Stock ID (e.g. 1)"
                  value={priceLookupStockId}
                  onChange={(e) => setPriceLookupStockId(e.target.value)}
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
                  GET /stocks/prices/&#123;id&#125;
                </button>
              </div>
            </div>

            {/* Danger Zone: Clear Tables */}
            <div className="form-group" style={{ marginBottom: 0 }}>
              <label>E. Database Table Maintenance</label>
              <div className="btn-group">
                <button
                  className="btn btn-secondary btn-sm"
                  style={{ borderColor: "rgba(239, 68, 68, 0.4)", color: "#fca5a5" }}
                  onClick={() => {
                    if (
                      window.confirm(
                        "Are you sure you want to clear all price records (DELETE /stocks/prices/clear)?"
                      )
                    ) {
                      callStockPipelineEndpoint(
                        "DELETE",
                        "/stocks/prices/clear",
                        "Clear all records in stock_prices table"
                      );
                    }
                  }}
                >
                  DELETE /prices/clear
                </button>
                <button
                  className="btn btn-secondary btn-sm"
                  style={{ borderColor: "rgba(239, 68, 68, 0.4)", color: "#fca5a5" }}
                  onClick={() => {
                    if (
                      window.confirm(
                        "Are you sure you want to delete all stocks (DELETE /stocks)?"
                      )
                    ) {
                      callStockPipelineEndpoint(
                        "DELETE",
                        "/stocks",
                        "Clear all records in stocks table"
                      );
                    }
                  }}
                >
                  DELETE /stocks
                </button>
              </div>
            </div>
          </div>
        </aside>

        {/* Main Content Area */}
        <main>
          {/* Real-Time Progress Bar Card */}
          <div className="progress-card">
            <div className="progress-header">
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
                <span
                  dangerouslySetInnerHTML={{ __html: statusHtml }}
                />
              </div>
              <div className="progress-meta">
                <span>{elapsedSecStr}</span>
                <span className="progress-pct">{percent}%</span>
              </div>
            </div>
            <div className="progress-track">
              <div
                className={`progress-fill ${
                  progressState === "idle" ? "" : progressState
                }`}
                style={{ width: `${percent}%` }}
              />
            </div>
            <div className="progress-steps">
              <span className={getStepClass(0)}>1. Dispatch MQTT</span>
              <span className={getStepClass(1)}>2. Load DB History</span>
              <span className={getStepClass(2)}>
                3. Feature &amp; Lag Engineering
              </span>
              <span className={getStepClass(3)}>
                4. Model Inference / Comparison
              </span>
              <span className={getStepClass(4)}>5. Consensus &amp; Reply</span>
            </div>
          </div>

          {/* Live Execution & MQTT Telemetry Log Console */}
          <div className="log-console-card">
            <div className="log-console-header">
              <div className="log-console-title">
                <span>&gt;_ Live Execution &amp; MQTT Telemetry Logs</span>
                <span className="muted">({logs.length} events)</span>
              </div>
              <div
                style={{
                  display: "flex",
                  gap: "0.45rem",
                  alignItems: "center",
                }}
              >
                <label
                  className="chip-label"
                  style={{ padding: "0.2rem 0.5rem", fontSize: "0.75rem" }}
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
            <div className="log-stream" ref={logStreamRef}>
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
          </div>

          {/* Horizon & View Tabs */}
          <div className="tabs">
            {availableHorizonKeys.map((hk) => (
              <button
                key={hk}
                className={`tab-btn ${activeTab === hk ? "active" : ""}`}
                onClick={() => setActiveTab(hk)}
              >
                Day {parseInt(hk, 10)} Forecast ({hk} Ahead)
              </button>
            ))}
            <button
              className={`tab-btn ${
                activeTab === "leaderboard" ? "active" : ""
              }`}
              onClick={() => setActiveTab("leaderboard")}
            >
              Accuracy Leaderboard (Validation &amp; Test)
            </button>
            <button
              className={`tab-btn ${activeTab === "raw" ? "active" : ""}`}
              onClick={() => setActiveTab("raw")}
            >
              Raw JSON Feedback
            </button>
            <button
              className={`tab-btn ${
                activeTab === "data_inspector" ? "active" : ""
              }`}
              onClick={() => setActiveTab("data_inspector")}
            >
              Stocks / Prices / Indicators Data
            </button>
          </div>

          {/* Horizon Prediction & Consensus View */}
          {activeTab !== "leaderboard" &&
            activeTab !== "raw" &&
            activeTab !== "data_inspector" && (
            <>
              <div className="card">
                <div className="card-header">
                  <div className="card-title">
                    Consensus &amp; Best Model Pick ({activeTab} Ahead)
                  </div>
                  <span className="muted">
                    {currentStock
                      ? `Stock ID: ${currentStock.stock_id} • Latest Session: ${currentStock.datetime}`
                      : ""}
                  </span>
                </div>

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
                            `Category ${consensus.majority_vote_category}`}
                        </span>
                      ) : (
                        "—"
                      )}
                    </div>
                    <div className="stat-sub">
                      {currentHorizonData
                        ? `Agreement: ${(
                            (consensus.category_agreement_ratio || 0) * 100
                          ).toFixed(1)}% of ${
                            currentHorizonData.methods_count
                          } methods`
                        : "Run prediction to view"}
                    </div>
                  </div>

                  <div className="stat-box">
                    <div className="stat-label">Mean Predicted Return</div>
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
                        </span>
                      ) : (
                        "—"
                      )}
                    </div>
                    <div className="stat-sub">
                      Median: {consensus.median_predicted_return_pct || "—"}{" "}
                      {consensus.category_from_mean_label
                        ? `(${consensus.category_from_mean_label})`
                        : ""}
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
                      UP: {consensus.direction_votes?.UP || 0} methods | DOWN:{" "}
                      {consensus.direction_votes?.DOWN || 0} methods
                    </div>
                  </div>

                  <div className="stat-box">
                    <div className="stat-label">Top-Ranked Model Pick</div>
                    <div className="stat-value">
                      {consensus.best_ranked_model_pick
                        ? `${consensus.best_ranked_model_pick.model_name} (${consensus.best_ranked_model_pick.predicted_return_pct})`
                        : "—"}
                    </div>
                    <div className="stat-sub">
                      {consensus.best_ranked_model_pick
                        ? `Category ${consensus.best_ranked_model_pick.predicted_category}: ${consensus.best_ranked_model_pick.category_label}`
                        : "—"}
                    </div>
                  </div>
                </div>

                <div>
                  <label>Category Vote Distribution Across Methods</label>
                  <div className="vote-bars">
                    {categoryBins.map((b) => {
                      const cnt =
                        consensus.category_votes?.[`category_${b.id}`] || 0;
                      return (
                        <span
                          key={b.id}
                          className={`cat-badge ${b.cls}`}
                          style={{ gap: "0.5rem" }}
                        >
                          <span>{b.label}</span>
                          <strong>{cnt} votes</strong>
                        </span>
                      );
                    })}
                  </div>
                </div>
              </div>

              <div className="card">
                <div className="card-header">
                  <div className="card-title">
                    Side-by-Side Predictions by Method ({activeTab} Ahead)
                  </div>
                  <span className="muted">{methodsList.length} method(s)</span>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Rank</th>
                        <th>Method</th>
                        <th>Type</th>
                        <th>Predicted Return</th>
                        <th>Direction</th>
                        <th>Predicted Category</th>
                        <th>Class Probabilities (1..K)</th>
                        <th>Val Cat Acc</th>
                        <th>Val Dir Acc</th>
                        <th>Val MAE</th>
                        <th>Val Macro F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {methodsList.length === 0 ? (
                        <tr>
                          <td
                            colSpan={11}
                            className="muted"
                            style={{ textAlign: "center", padding: "2rem" }}
                          >
                            No prediction results loaded yet. Use the controls on
                            the left to send an MQTT prediction or comparison
                            request.
                          </td>
                        </tr>
                      ) : (
                        methodsList.map((m, idx) => {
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

                          let probaNode: React.ReactNode = (
                            <span className="muted">Derived from return</span>
                          );
                          if (m.category_probabilities) {
                            probaNode = Object.entries(
                              m.category_probabilities
                            )
                              .map(
                                ([k, v]) =>
                                  `C${k.replace("category_", "")}: ${(
                                    Number(v) * 100
                                  ).toFixed(0)}%`
                              )
                              .join(" • ");
                          }

                          return (
                            <tr key={m.model_key}>
                              <td>
                                <strong>#{m.rank || idx + 1}</strong>
                              </td>
                              <td>
                                <strong>{m.model_name}</strong>
                                <div className="muted">{m.model_key}</div>
                              </td>
                              <td>
                                <span
                                  className={`type-pill ${
                                    isReg ? "type-reg" : "type-clf"
                                  }`}
                                >
                                  {m.model_type}
                                </span>
                              </td>
                              <td className={retClass}>
                                {m.predicted_return_pct}{" "}
                                <span className="muted">
                                  ({Number(m.predicted_return).toFixed(4)})
                                </span>
                              </td>
                              <td className={dirClass}>
                                {m.predicted_direction}
                              </td>
                              <td>
                                <span className={`cat-badge ${catClass}`}>
                                  {m.category_label}
                                </span>
                              </td>
                              <td style={{ fontSize: "0.76rem" }}>
                                {probaNode}
                              </td>
                              <td>{fmtPct(m.val_category_accuracy)}</td>
                              <td>{fmtPct(m.val_direction_accuracy)}</td>
                              <td>{fmtNum(m.val_mae)}</td>
                              <td>{fmtNum(m.val_macro_f1)}</td>
                            </tr>
                          );
                        })
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}

          {/* Leaderboard Tab */}
          {activeTab === "leaderboard" && (
            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  Walk-Forward Validation &amp; Test Accuracy Leaderboard
                </div>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Rank</th>
                      <th>Method</th>
                      <th>Type</th>
                      <th>Horizon</th>
                      <th>Selection Score</th>
                      <th>Val Cat Acc</th>
                      <th>Val ±1 Cat Acc</th>
                      <th>Val Macro F1</th>
                      <th>Val Kappa</th>
                      <th>Val Dir Acc</th>
                      <th>Val MAE</th>
                      <th>Test Cat Acc</th>
                      <th>Test Dir Acc</th>
                    </tr>
                  </thead>
                  <tbody>
                    {leaderboardRows.length === 0 ? (
                      <tr>
                        <td
                          colSpan={13}
                          className="muted"
                          style={{ textAlign: "center", padding: "1.5rem" }}
                        >
                          Run &quot;Compare All Methods&quot; first to populate
                          the leaderboard.
                        </td>
                      </tr>
                    ) : (
                      leaderboardRows.map((r, i) => {
                        const isReg = r.model_type === "regression";
                        return (
                          <tr key={`${r.hKey}-${r.model_key}-${i}`}>
                            <td>
                              <strong>#{r.rank || i + 1}</strong>
                            </td>
                            <td>
                              <strong>{r.model_name}</strong>{" "}
                              <span className="muted">({r.model_key})</span>
                            </td>
                            <td>
                              <span
                                className={`type-pill ${
                                  isReg ? "type-reg" : "type-clf"
                                }`}
                              >
                                {r.model_type}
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
            </div>
          )}

          {/* Raw JSON Tab */}
          {activeTab === "raw" && (
            <div className="card">
              <div className="card-header">
                <div className="card-title">
                  Raw MQTT Response Payload (from <code>model/result</code>)
                </div>
              </div>
              <pre className="json-viewer">
                {JSON.stringify(latestResponse || {}, null, 2)}
              </pre>
            </div>
          )}

          {/* Stocks / Prices / Indicators Data Inspector Tab */}
          {activeTab === "data_inspector" && (
            <div className="card">
              <div className="card-header">
                <div className="card-title">{dataInspectorTitle}</div>
                <span className="muted">
                  {Array.isArray(dataInspectorPayload)
                    ? `${dataInspectorPayload.length} record(s)`
                    : dataInspectorPayload && typeof dataInspectorPayload === "object"
                    ? `${Object.keys(dataInspectorPayload).length} key(s)`
                    : ""}
                </span>
              </div>
              <pre className="json-viewer">
                {dataInspectorPayload !== null
                  ? JSON.stringify(dataInspectorPayload, null, 2)
                  : "Use card '4. Stocks, Prices & Indicators Endpoints' on the left to query or trigger any stock, price, or indicator endpoint."}
              </pre>
            </div>
          )}
        </main>
      </div>
    </>
  );
}
