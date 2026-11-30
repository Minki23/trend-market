package com.trendmarket.DataCollectionService.service;

import com.trendmarket.DataCollectionService.dto.DailyRoutineRequestDTO;
import com.trendmarket.DataCollectionService.dto.ModelRequestDTO;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

@Service
public class DailyRoutineService {

    private static final Logger logger = LoggerFactory.getLogger(DailyRoutineService.class);

    private final PriceService priceService;
    private final ModelPredictionService modelPredictionService;
    private volatile Map<String, Object> latestRoutineResult = new LinkedHashMap<>();
    private volatile Map<String, Object> currentStatus = new LinkedHashMap<>();

    public DailyRoutineService(
            PriceService priceService,
            ModelPredictionService modelPredictionService
    ) {
        this.priceService = priceService;
        this.modelPredictionService = modelPredictionService;
    }

    public Map<String, Object> runDailyRoutine(DailyRoutineRequestDTO incoming, long timeoutSeconds) {
        long routineStartNs = System.nanoTime();
        DailyRoutineRequestDTO req = incoming != null ? incoming : new DailyRoutineRequestDTO();
        String requestId = (req.getRequestId() != null && !req.getRequestId().isBlank())
                ? req.getRequestId()
                : "routine-" + UUID.randomUUID().toString().substring(0, 8);

        boolean skipPricePull = Boolean.TRUE.equals(req.getSkipPricePull());
        boolean pullAllStocks = Boolean.TRUE.equals(req.getPullAllStocks());
        boolean skipIndicators = Boolean.TRUE.equals(req.getSkipIndicators());

        Map<String, Object> stepsSummary = new LinkedHashMap<>();
        updateStepStatus(requestId, "running", 1, "Starting 4-step Daily Routine...", stepsSummary);

        // =========================================================================
        // STEP 1: Pull Stock Prices
        // =========================================================================
        long step1StartNs = System.nanoTime();
        Map<String, Object> step1Result = new LinkedHashMap<>();
        if (skipPricePull) {
            step1Result.put("status", "skipped");
            step1Result.put("message", "Skipped price pull (using existing stock prices in database)");
            step1Result.put("elapsed_ms", 0L);
            stepsSummary.put("step1_pull_prices", step1Result);
            modelPredictionService.recordActivityLog(
                    "INFO",
                    "DailyRoutine",
                    "[Step 1/4] Skipped stock price pull (using existing database prices).",
                    requestId,
                    18
            );
        } else {
            modelPredictionService.recordActivityLog(
                    "INFO",
                    "DailyRoutine",
                    String.format("[Step 1/4] Pulling incremental stock prices (%s)...",
                            pullAllStocks ? "all database stocks" : "active stocks with price history"),
                    requestId,
                    8
            );
            long pullTimeout = timeoutSeconds <= 0 ? 0L : Math.max(30L, timeoutSeconds / 2);
            Map<String, Object> pullOut = priceService.pullPricesAndAwait(pullAllStocks, pullTimeout);
            step1Result.putAll(pullOut);
            step1Result.put("elapsed_ms", elapsedMillis(step1StartNs));
            stepsSummary.put("step1_pull_prices", step1Result);
            modelPredictionService.recordActivityLog(
                    "INFO",
                    "DailyRoutine",
                    String.format("[Step 1/4] Price pull finished (%s): sent=%s, skipped=%s, failed=%s in %dms",
                            step1Result.getOrDefault("status", "completed"),
                            step1Result.getOrDefault("sent", 0),
                            step1Result.getOrDefault("skipped", 0),
                            step1Result.getOrDefault("failed", 0),
                            step1Result.get("elapsed_ms")),
                    requestId,
                    25
            );
        }

        // =========================================================================
        // STEP 2: Calculate Technical Indicators
        // =========================================================================
        long step2StartNs = System.nanoTime();
        Map<String, Object> step2Result = new LinkedHashMap<>();
        if (skipIndicators) {
            step2Result.put("status", "skipped");
            step2Result.put("message", "Skipped indicator calculation (using existing indicators in database)");
            step2Result.put("elapsed_ms", 0L);
            stepsSummary.put("step2_calculate_indicators", step2Result);
            modelPredictionService.recordActivityLog(
                    "INFO",
                    "DailyRoutine",
                    "[Step 2/4] Skipped technical indicator calculation.",
                    requestId,
                    40
            );
        } else {
            modelPredictionService.recordActivityLog(
                    "INFO",
                    "DailyRoutine",
                    "[Step 2/4] Calculating technical indicators across updated stocks...",
                    requestId,
                    30
            );
            Map<String, Object> indOut = priceService.runIndicatorCheckSync();
            step2Result.putAll(indOut);
            step2Result.put("elapsed_ms", elapsedMillis(step2StartNs));
            stepsSummary.put("step2_calculate_indicators", step2Result);
            modelPredictionService.recordActivityLog(
                    "INFO",
                    "DailyRoutine",
                    String.format("[Step 2/4] Indicators calculated: tickers_updated=%s, records_persisted=%s in %dms",
                            step2Result.getOrDefault("tickers_updated", 0),
                            step2Result.getOrDefault("records_persisted", 0),
                            step2Result.get("elapsed_ms")),
                    requestId,
                    48
            );
        }

        // =========================================================================
        // STEP 3 & 4: Predict All Next 1/2 Day Prices & Compute Diversified Allocations
        // =========================================================================
        long step3StartNs = System.nanoTime();
        List<Integer> horizons = (req.getHorizons() != null && !req.getHorizons().isEmpty())
                ? req.getHorizons()
                : List.of(1, 2);
        String modelChoice = (req.getModel() != null && !req.getModel().isBlank())
                ? req.getModel().trim()
                : "all";
        Double budget = req.getBudget() != null && req.getBudget() > 0 ? req.getBudget() : 10000.0;
        Integer topK = req.getTopK() != null && req.getTopK() > 0 ? req.getTopK() : 5;
        Double maxAllocPct = req.getMaxAllocationPct() != null && req.getMaxAllocationPct() > 0
                ? req.getMaxAllocationPct()
                : 25.0;
        String allocMode = (req.getAllocationMode() != null && !req.getAllocationMode().isBlank())
                ? req.getAllocationMode().trim()
                : "weighted";
        String rankingHorizon = (req.getRankingHorizon() != null && !req.getRankingHorizon().isBlank())
                ? req.getRankingHorizon().trim()
                : "combined_1d_2d";

        modelPredictionService.recordActivityLog(
                "INFO",
                "DailyRoutine",
                String.format("[Step 3/4] Predicting 1d & 2d prices (model=%s) & [Step 4/4] computing diversified investments (budget=%.2f, topK=%d, maxPerStock=%.1f%%, mode=%s)...",
                        modelChoice, budget, topK, maxAllocPct, allocMode),
                requestId,
                55
        );

        ModelRequestDTO modelReq = ModelRequestDTO.builder()
                .requestId(requestId)
                .stockId(req.getStockId())
                .stockIds(req.getStockIds())
                .ticker(req.getTicker())
                .tickers(req.getTickers())
                .maxStocks(req.getMaxStocks())
                .xtbOnly(req.getXtbOnly() != null ? req.getXtbOnly() : true)
                .model(modelChoice)
                .models(req.getModels())
                .horizons(horizons)
                .thresholds(req.getThresholds())
                .includeMetrics(true)
                .budget(budget)
                .topK(topK)
                .maxAllocationPct(maxAllocPct)
                .allocationMode(allocMode)
                .rankingHorizon(rankingHorizon)
                .minPredictedReturnPct(req.getMinPredictedReturnPct() != null ? req.getMinPredictedReturnPct() : 0.5)
                .minPredictedCategory(req.getMinPredictedCategory() != null ? req.getMinPredictedCategory() : 3)
                .roundWholeShares(req.getRoundWholeShares() != null ? req.getRoundWholeShares() : true)
                .filterUnprofitableAfterFees(req.getFilterUnprofitableAfterFees() != null ? req.getFilterUnprofitableAfterFees() : true)
                .preset(req.getPreset() != null ? req.getPreset() : "gpw_standard")
                .commissionPct(req.getCommissionPct())
                .minCommission(req.getMinCommission())
                .slippagePct(req.getSlippagePct())
                .fxFeePct(req.getFxFeePct())
                .fixedFeePerTrade(req.getFixedFeePerTrade())
                .taxRatePct(req.getTaxRatePct())
                .build();

        long modelTimeout = timeoutSeconds <= 0 ? 0L : Math.max(60L, timeoutSeconds);
        Map<String, Object> predictionResponse = "all".equalsIgnoreCase(modelChoice)
                ? modelPredictionService.compareAllMethods(modelReq, modelTimeout)
                : modelPredictionService.predict(modelReq, modelTimeout);

        long step3And4Ms = elapsedMillis(step3StartNs);
        int stocksEvaluated = predictionResponse.get("stocks") instanceof List<?> list ? list.size() : 0;

        Map<String, Object> step3Result = new LinkedHashMap<>();
        step3Result.put("status", predictionResponse.getOrDefault("status", "ok"));
        step3Result.put("stocks_predicted", stocksEvaluated);
        step3Result.put("horizons", horizons);
        step3Result.put("model", modelChoice);
        step3Result.put("elapsed_ms", step3And4Ms);
        stepsSummary.put("step3_predict_prices", step3Result);

        Map<String, Object> step4Result = new LinkedHashMap<>();
        Object invPlanObj = predictionResponse.get("investment_plan");
        if (invPlanObj instanceof Map<?, ?> invPlanMap) {
            int picksCount = invPlanMap.get("allocations") instanceof List<?> allocs ? allocs.size() : 0;
            step4Result.put("status", "completed");
            step4Result.put("recommended_positions", picksCount);
            step4Result.put("budget", invPlanMap.get("budget"));
            step4Result.put("total_allocated_capital", invPlanMap.get("total_allocated_capital"));
            step4Result.put("unallocated_cash", invPlanMap.get("unallocated_cash"));
            step4Result.put("allocation_mode", allocMode);
            step4Result.put("max_allocation_pct", maxAllocPct);
        } else {
            step4Result.put("status", predictionResponse.getOrDefault("status", "error"));
        }
        stepsSummary.put("step4_best_investments", step4Result);

        long totalElapsedMs = elapsedMillis(routineStartNs);
        Map<String, Object> finalResponse = new LinkedHashMap<>(predictionResponse);
        finalResponse.put("request_id", requestId);
        finalResponse.put("action", "daily_routine");
        finalResponse.put("timestamp", Instant.now().toString());
        finalResponse.put("total_elapsed_ms", totalElapsedMs);
        finalResponse.put("total_elapsed_sec", Math.round((totalElapsedMs / 10.0)) / 100.0);
        finalResponse.put("routine_steps", stepsSummary);

        latestRoutineResult = finalResponse;
        updateStepStatus(requestId, "completed", 4, "Daily Routine completed in " + (totalElapsedMs / 1000.0) + "s", stepsSummary);
        modelPredictionService.recordActivityLog(
                "SUCCESS",
                "DailyRoutine",
                String.format("[Done] 4-step Daily Routine completed in %.2fs (stocks_predicted=%d).",
                        totalElapsedMs / 1000.0, stocksEvaluated),
                requestId,
                100
        );
        return finalResponse;
    }

    public Map<String, Object> getLatestRoutineResult() {
        return latestRoutineResult;
    }

    public Map<String, Object> getCurrentStatus() {
        return currentStatus;
    }

    private void updateStepStatus(String requestId, String status, int step, String message, Map<String, Object> stepsSummary) {
        Map<String, Object> st = new LinkedHashMap<>();
        st.put("request_id", requestId);
        st.put("status", status);
        st.put("current_step", step);
        st.put("message", message);
        st.put("timestamp", Instant.now().toString());
        st.put("steps", new LinkedHashMap<>(stepsSummary));
        currentStatus = st;
    }

    private long elapsedMillis(long startedAt) {
        return (System.nanoTime() - startedAt) / 1_000_000;
    }
}
