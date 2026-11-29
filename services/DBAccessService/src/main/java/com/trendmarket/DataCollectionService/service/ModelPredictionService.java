package com.trendmarket.DataCollectionService.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.trendmarket.DataCollectionService.data.Stock;
import com.trendmarket.DataCollectionService.dto.ModelRequestDTO;
import com.trendmarket.DataCollectionService.mqtt.MqttTopics;
import com.trendmarket.DataCollectionService.repository.StockRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.integration.mqtt.support.MqttHeaders;
import org.springframework.integration.support.MessageBuilder;
import org.springframework.messaging.MessageChannel;
import org.springframework.stereotype.Service;

import java.time.Instant;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicLong;

@Service
public class ModelPredictionService {

    private static final Logger logger = LoggerFactory.getLogger(ModelPredictionService.class);
    private static final int MAX_LOG_ENTRIES = 300;

    private final ObjectMapper objectMapper;
    private final StockRepository stockRepository;
    private final MessageChannel mqttOutboundChannel;
    private final ConcurrentHashMap<String, CompletableFuture<Map<String, Object>>> pendingRequests =
            new ConcurrentHashMap<>();
    private final Deque<Map<String, Object>> activityLogs = new ConcurrentLinkedDeque<>();
    private final AtomicLong logSequence = new AtomicLong(0);
    private volatile Map<String, Object> latestResult = new LinkedHashMap<>();
    private volatile Map<String, Object> latestProgress = new LinkedHashMap<>();

    public ModelPredictionService(
            ObjectMapper objectMapper,
            StockRepository stockRepository,
            @Qualifier("mqttOutboundChannel") MessageChannel mqttOutboundChannel
    ) {
        this.objectMapper = objectMapper;
        this.stockRepository = stockRepository;
        this.mqttOutboundChannel = mqttOutboundChannel;
        appendLog("INFO", "DBAccessService", "ModelPredictionService initialized. Subscribed to model/result and model/progress.", null, 0);
    }

    public Map<String, Object> predict(ModelRequestDTO request, long timeoutSeconds) {
        ModelRequestDTO prepared = prepareRequest(request);
        appendLog(
                "INFO",
                "MQTT-Out",
                String.format("Publishing predict request (id=%s, stockId=%s, model=%s, horizons=%s) to topic '%s'",
                        prepared.getRequestId(), prepared.getStockId(), prepared.getModel(), prepared.getHorizons(), MqttTopics.MODEL_PREDICT),
                prepared.getRequestId(),
                5
        );
        return sendAndAwait(MqttTopics.MODEL_PREDICT, prepared, timeoutSeconds);
    }

    public Map<String, Object> compareAllMethods(ModelRequestDTO request, long timeoutSeconds) {
        ModelRequestDTO prepared = prepareRequest(request);
        appendLog(
                "INFO",
                "MQTT-Out",
                String.format("Publishing compare-all-methods request (id=%s, stockId=%s, horizons=%s) to topic '%s'",
                        prepared.getRequestId(), prepared.getStockId(), prepared.getHorizons(), MqttTopics.MODEL_COMPARE),
                prepared.getRequestId(),
                5
        );
        return sendAndAwait(MqttTopics.MODEL_COMPARE, prepared, timeoutSeconds);
    }

    public Map<String, Object> updateOrGetConfig(ModelRequestDTO request, long timeoutSeconds) {
        ModelRequestDTO prepared = prepareRequest(request);
        appendLog(
                "INFO",
                "MQTT-Out",
                String.format("Publishing config request (id=%s, thresholds=%s) to topic '%s'",
                        prepared.getRequestId(), prepared.getThresholds(), MqttTopics.MODEL_CONFIG),
                prepared.getRequestId(),
                10
        );
        return sendAndAwait(MqttTopics.MODEL_CONFIG, prepared, timeoutSeconds);
    }

    public Map<String, Object> triggerTraining(ModelRequestDTO request, boolean waitForCompletion, long timeoutSeconds) {
        ModelRequestDTO prepared = prepareRequest(request);
        String requestId = ensureRequestId(prepared);
        appendLog(
                "INFO",
                "MQTT-Out",
                String.format("Publishing training job (id=%s, horizons=%s, thresholds=%s) to topic '%s'",
                        requestId, prepared.getHorizons(), prepared.getThresholds(), MqttTopics.MODEL_TRAIN),
                requestId,
                5
        );
        if (!waitForCompletion) {
            publishToMqtt(MqttTopics.MODEL_TRAIN, prepared);
            Map<String, Object> accepted = new LinkedHashMap<>();
            accepted.put("request_id", requestId);
            accepted.put("status", "accepted");
            accepted.put("topic", MqttTopics.MODEL_TRAIN);
            accepted.put("message", "Training request dispatched via MQTT to ModelService");
            return accepted;
        }
        return sendAndAwait(MqttTopics.MODEL_TRAIN, prepared, timeoutSeconds);
    }

    public Map<String, Object> getLatestResult() {
        return latestResult;
    }

    public Map<String, Object> getProgressAndLogs() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("progress", latestProgress);
        out.put("pending_requests", new ArrayList<>(pendingRequests.keySet()));
        out.put("logs", new ArrayList<>(activityLogs));
        return out;
    }

    public void handleProgress(String payload) {
        try {
            Map<String, Object> prog = objectMapper.readValue(
                    payload,
                    new TypeReference<Map<String, Object>>() {}
            );
            latestProgress = prog;
            String reqId = prog.get("request_id") != null ? prog.get("request_id").toString() : null;
            String msg = prog.get("message") != null ? prog.get("message").toString() : "Progress update";
            int pct = prog.get("percent") instanceof Number ? ((Number) prog.get("percent")).intValue() : 0;
            String status = prog.get("status") != null ? prog.get("status").toString() : "running";
            String level = "error".equalsIgnoreCase(status) ? "ERROR" : "INFO";
            String action = prog.get("action") != null ? prog.get("action").toString() : "";
            String source = action.startsWith("simulation") ? "SimulationService" : "ModelService";
            appendLog(level, source, String.format("[%d%%] %s", pct, msg), reqId, pct);
        } catch (Exception e) {
            logger.warn("Failed to parse progress payload: {}", e.getMessage());
        }
    }

    public void handleResult(String payload) {
        try {
            Map<String, Object> result = objectMapper.readValue(
                    payload,
                    new TypeReference<Map<String, Object>>() {}
            );
            latestResult = result;
            Object reqIdObj = result.get("request_id");
            String requestId = reqIdObj != null ? reqIdObj.toString() : null;
            String status = result.get("status") != null ? result.get("status").toString() : "ok";
            Object elapsed = result.get("elapsed_sec");

            Map<String, Object> doneProg = new LinkedHashMap<>();
            doneProg.put("request_id", requestId);
            doneProg.put("status", "ok".equalsIgnoreCase(status) ? "completed" : "error");
            doneProg.put("percent", 100);
            doneProg.put("message", "ok".equalsIgnoreCase(status)
                    ? String.format("Received final response on model/result (elapsed=%ss)", elapsed)
                    : String.format("ModelService error: %s", result.get("error")));
            doneProg.put("timestamp", Instant.now().toString());
            latestProgress = doneProg;

            appendLog(
                    "ok".equalsIgnoreCase(status) ? "SUCCESS" : "ERROR",
                    "MQTT-In",
                    String.format("Received response on '%s' (id=%s, status=%s, elapsed=%ss, bytes=%d)",
                            MqttTopics.MODEL_RESULT, requestId, status, elapsed, payload.length()),
                    requestId,
                    100
            );

            if (requestId != null) {
                CompletableFuture<Map<String, Object>> future = pendingRequests.remove(requestId);
                if (future != null) {
                    future.complete(result);
                }
            }
        } catch (Exception e) {
            logger.error("Failed to parse ModelService result from MQTT: {}", e.getMessage(), e);
            appendLog("ERROR", "MQTT-In", "Failed to parse JSON result from model/result: " + e.getMessage(), null, 100);
        }
    }

    public void recordActivityLog(String level, String source, String message, String requestId, int percent) {
        Map<String, Object> prog = new LinkedHashMap<>();
        prog.put("request_id", requestId);
        prog.put("status", "ERROR".equalsIgnoreCase(level) ? "error" : (percent >= 100 ? "completed" : "running"));
        prog.put("percent", percent);
        prog.put("message", message);
        prog.put("timestamp", Instant.now().toString());
        latestProgress = prog;
        appendLog(level, source, message, requestId, percent);
    }

    private void appendLog(String level, String source, String message, String requestId, int percent) {
        Map<String, Object> entry = new LinkedHashMap<>();
        entry.put("seq", logSequence.incrementAndGet());
        entry.put("timestamp", Instant.now().toString());
        entry.put("level", level);
        entry.put("source", source);
        entry.put("request_id", requestId);
        entry.put("percent", percent);
        entry.put("message", message);
        activityLogs.addLast(entry);
        while (activityLogs.size() > MAX_LOG_ENTRIES) {
            activityLogs.pollFirst();
        }
    }

    private ModelRequestDTO prepareRequest(ModelRequestDTO incoming) {
        ModelRequestDTO req = incoming != null ? incoming : new ModelRequestDTO();
        ensureRequestId(req);

        if (req.getStockId() == null && req.getTicker() != null && !req.getTicker().isBlank()) {
            String ticker = req.getTicker().trim();
            Stock stock = stockRepository.findByTicker(ticker)
                    .orElseThrow(() -> new IllegalArgumentException("Stock not found for ticker: " + ticker));
            req.setStockId(stock.getStockId());
            appendLog("INFO", "DB-Lookup", String.format("Resolved ticker '%s' -> stock_id=%d", ticker, stock.getStockId()), req.getRequestId(), 3);
        }

        if ((req.getStockIds() == null || req.getStockIds().isEmpty())
                && req.getTickers() != null && !req.getTickers().isEmpty()) {
            List<Long> resolvedIds = new ArrayList<>();
            for (String ticker : req.getTickers()) {
                if (ticker == null || ticker.isBlank()) {
                    continue;
                }
                Stock stock = stockRepository.findByTicker(ticker.trim())
                        .orElseThrow(() -> new IllegalArgumentException("Stock not found for ticker: " + ticker));
                resolvedIds.add(stock.getStockId());
            }
            req.setStockIds(resolvedIds);
        }

        return req;
    }

    private String ensureRequestId(ModelRequestDTO req) {
        if (req.getRequestId() == null || req.getRequestId().isBlank()) {
            req.setRequestId("db-" + UUID.randomUUID().toString().substring(0, 8));
        }
        return req.getRequestId();
    }

    private void publishToMqtt(String topic, ModelRequestDTO request) {
        try {
            String payload = objectMapper.writeValueAsString(request);
            Map<String, Object> startProg = new LinkedHashMap<>();
            startProg.put("request_id", request.getRequestId());
            startProg.put("status", "running");
            startProg.put("percent", 5);
            startProg.put("message", "Dispatched MQTT message to " + topic + " (" + payload.length() + " bytes)");
            startProg.put("timestamp", Instant.now().toString());
            latestProgress = startProg;

            mqttOutboundChannel.send(
                    MessageBuilder.withPayload(payload)
                            .setHeader(MqttHeaders.TOPIC, topic)
                            .build()
            );
        } catch (Exception e) {
            appendLog("ERROR", "MQTT-Out", "Failed to publish to " + topic + ": " + e.getMessage(), request.getRequestId(), 100);
            throw new IllegalStateException("Failed to publish MQTT message to topic " + topic, e);
        }
    }

    private Map<String, Object> sendAndAwait(String topic, ModelRequestDTO request, long timeoutSeconds) {
        String requestId = ensureRequestId(request);
        CompletableFuture<Map<String, Object>> future = new CompletableFuture<>();
        pendingRequests.put(requestId, future);

        try {
            publishToMqtt(topic, request);
            if (timeoutSeconds <= 0) {
                return future.get();
            }
            return future.get(timeoutSeconds, TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            pendingRequests.remove(requestId, future);
            appendLog("WARN", "DBAccessService", String.format("Timed out after %ds waiting for reply on model/result (id=%s)", timeoutSeconds, requestId), requestId, 100);
            Map<String, Object> timeoutResp = new LinkedHashMap<>();
            timeoutResp.put("request_id", requestId);
            timeoutResp.put("status", "timeout");
            timeoutResp.put("topic", topic);
            timeoutResp.put("message", "Timed out waiting for ModelService response on " + MqttTopics.MODEL_RESULT);
            return timeoutResp;
        } catch (InterruptedException e) {
            pendingRequests.remove(requestId, future);
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for ModelService response", e);
        } catch (ExecutionException e) {
            pendingRequests.remove(requestId, future);
            throw new IllegalStateException("ModelService request failed", e.getCause());
        } catch (RuntimeException e) {
            pendingRequests.remove(requestId, future);
            throw e;
        }
    }
}
