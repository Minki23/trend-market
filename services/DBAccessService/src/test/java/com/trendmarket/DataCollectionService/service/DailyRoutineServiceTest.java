package com.trendmarket.DataCollectionService.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.trendmarket.DataCollectionService.dto.DailyRoutineRequestDTO;
import com.trendmarket.DataCollectionService.dto.SimulationRequestDTO;
import com.trendmarket.DataCollectionService.mqtt.MqttTopics;
import com.trendmarket.DataCollectionService.repository.StockRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.integration.mqtt.support.MqttHeaders;
import org.springframework.messaging.Message;
import org.springframework.messaging.MessageChannel;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

class DailyRoutineServiceTest {

    private PriceService priceService;
    private ModelPredictionService modelPredictionService;
    private DailyRoutineService dailyRoutineService;
    private ObjectMapper objectMapper;
    private StockRepository stockRepository;
    private MessageChannel mqttOutboundChannel;
    private SimulationService simulationService;

    @BeforeEach
    void setUp() {
        priceService = mock(PriceService.class);
        objectMapper = new ObjectMapper();
        stockRepository = mock(StockRepository.class);
        mqttOutboundChannel = mock(MessageChannel.class);
        modelPredictionService = new ModelPredictionService(objectMapper, stockRepository, mqttOutboundChannel);
        dailyRoutineService = new DailyRoutineService(priceService, modelPredictionService);
        simulationService = new SimulationService(objectMapper, stockRepository, mqttOutboundChannel, modelPredictionService);
    }

    @Test
    void fullDailyRoutineExecutesAllFourStepsAndReturnsDiversifiedPlan() {
        when(priceService.pullPricesAndAwait(eq(false), anyLong()))
                .thenReturn(Map.of("status", "completed", "sent", 12, "skipped", 380, "failed", 0, "total", 392));
        when(priceService.runIndicatorCheckSync())
                .thenReturn(Map.of("status", "completed", "tickers_updated", 12, "tickers_skipped", 380, "records_persisted", 12));

        when(mqttOutboundChannel.send(any())).thenAnswer(invocation -> {
            Message<?> msg = invocation.getArgument(0);
            assertEquals(MqttTopics.MODEL_COMPARE, msg.getHeaders().get(MqttHeaders.TOPIC));
            Map<?, ?> payload = objectMapper.readValue(msg.getPayload().toString(), Map.class);
            String reqId = payload.get("request_id").toString();
            assertEquals(20000.0, ((Number) payload.get("budget")).doubleValue());
            assertEquals(4, ((Number) payload.get("top_k")).intValue());
            assertEquals(25.0, ((Number) payload.get("max_allocation_pct")).doubleValue());

            String reply = String.format(
                    "{\"request_id\":\"%s\",\"status\":\"ok\",\"stocks\":[{\"stock_id\":1,\"ticker\":\"AAPL\"}],\"investment_plan\":{\"budget\":20000.0,\"total_allocated_capital\":5000.0,\"unallocated_cash\":15000.0,\"allocations\":[{\"ticker\":\"AAPL\",\"allocated_amount\":5000.0,\"shares\":25}]}}",
                    reqId
            );
            modelPredictionService.handleResult(reply);
            return true;
        });

        DailyRoutineRequestDTO req = DailyRoutineRequestDTO.builder()
                .skipPricePull(false)
                .pullAllStocks(false)
                .skipIndicators(false)
                .budget(20000.0)
                .topK(4)
                .maxAllocationPct(25.0)
                .allocationMode("weighted")
                .rankingHorizon("combined_1d_2d")
                .build();

        Map<String, Object> out = dailyRoutineService.runDailyRoutine(req, 0);
        assertEquals("daily_routine", out.get("action"));
        assertEquals("ok", out.get("status"));
        assertNotNull(out.get("routine_steps"));
        assertNotNull(out.get("investment_plan"));

        @SuppressWarnings("unchecked")
        Map<String, Object> steps = (Map<String, Object>) out.get("routine_steps");
        assertTrue(steps.containsKey("step1_pull_prices"));
        assertTrue(steps.containsKey("step2_calculate_indicators"));
        assertTrue(steps.containsKey("step3_predict_prices"));
        assertTrue(steps.containsKey("step4_best_investments"));

        verify(priceService, times(1)).pullPricesAndAwait(eq(false), eq(0L));
        verify(priceService, times(1)).runIndicatorCheckSync();
        assertEquals(out, dailyRoutineService.getLatestRoutineResult());
        assertEquals("completed", dailyRoutineService.getCurrentStatus().get("status"));
    }

    @Test
    void quickDailyRoutineSkipsPricePullAndIndicators() {
        when(mqttOutboundChannel.send(any())).thenAnswer(invocation -> {
            Message<?> msg = invocation.getArgument(0);
            assertEquals(MqttTopics.MODEL_PREDICT, msg.getHeaders().get(MqttHeaders.TOPIC));
            Map<?, ?> payload = objectMapper.readValue(msg.getPayload().toString(), Map.class);
            String reqId = payload.get("request_id").toString();

            String reply = String.format(
                    "{\"request_id\":\"%s\",\"status\":\"ok\",\"stocks\":[],\"investment_plan\":{\"budget\":10000.0,\"allocations\":[]}}",
                    reqId
            );
            modelPredictionService.handleResult(reply);
            return true;
        });

        DailyRoutineRequestDTO req = DailyRoutineRequestDTO.builder()
                .skipPricePull(true)
                .skipIndicators(true)
                .model("xgboost")
                .horizons(List.of(1, 2))
                .build();

        Map<String, Object> out = dailyRoutineService.runDailyRoutine(req, 0);
        assertEquals("ok", out.get("status"));
        verify(priceService, never()).pullPricesAndAwait(anyBoolean(), anyLong());
        verify(priceService, never()).runIndicatorCheckSync();
    }

    @Test
    void simulationServiceStreamsPartialSimulationProgressAndHandlesUnlimitedTimeout() {
        String partialProgressPayload = """
                {
                  "request_id": "sim-live-1",
                  "action": "simulation/run",
                  "status": "running",
                  "percent": 65,
                  "message": "[Day 13/20] Simulated 2026-11-10",
                  "partial_simulation": {
                    "is_partial": true,
                    "trading_sessions": 13,
                    "total_trading_sessions": 20,
                    "initial_capital": 10000.0
                  }
                }
                """;
        simulationService.handleProgress(partialProgressPayload);
        assertEquals(Boolean.TRUE, simulationService.getLatestSimulationResult().get("is_partial"));
        assertEquals(13, ((Number) simulationService.getLatestSimulationResult().get("trading_sessions")).intValue());

        when(mqttOutboundChannel.send(any())).thenAnswer(invocation -> {
            Message<?> msg = invocation.getArgument(0);
            assertEquals(MqttTopics.SIMULATION_RUN, msg.getHeaders().get(MqttHeaders.TOPIC));
            Map<?, ?> payload = objectMapper.readValue(msg.getPayload().toString(), Map.class);
            String reqId = payload.get("request_id").toString();
            assertEquals(25.0, ((Number) payload.get("max_allocation_pct")).doubleValue());

            String finalReply = String.format(
                    "{\"request_id\":\"%s\",\"status\":\"ok\",\"trading_sessions\":20,\"max_allocation_pct\":25.0}",
                    reqId
            );
            simulationService.handleResult(finalReply);
            return true;
        });

        SimulationRequestDTO simReq = SimulationRequestDTO.builder()
                .model("xgboost")
                .horizon(2)
                .initialCapital(10000.0)
                .maxAllocationPct(25.0)
                .allocationMode("weighted")
                .rankingHorizon("combined_1d_2d")
                .roundWholeShares(true)
                .filterUnprofitableAfterFees(true)
                .build();

        Map<String, Object> simRes = simulationService.runSimulation(simReq, 0);
        assertEquals("ok", simRes.get("status"));
        assertEquals(20, ((Number) simRes.get("trading_sessions")).intValue());
    }
}
