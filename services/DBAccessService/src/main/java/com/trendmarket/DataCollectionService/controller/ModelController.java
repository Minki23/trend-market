package com.trendmarket.DataCollectionService.controller;

import com.trendmarket.DataCollectionService.dto.ModelRequestDTO;
import com.trendmarket.DataCollectionService.service.ModelPredictionService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/models")
@CrossOrigin(origins = "*")
public class ModelController {

    private final ModelPredictionService modelPredictionService;

    public ModelController(ModelPredictionService modelPredictionService) {
        this.modelPredictionService = modelPredictionService;
    }

    @PostMapping("/predict")
    public ResponseEntity<Map<String, Object>> predict(
            @RequestBody ModelRequestDTO request,
            @RequestParam(defaultValue = "180") long timeoutSeconds
    ) {
        return ResponseEntity.ok(modelPredictionService.predict(request, timeoutSeconds));
    }

    @GetMapping("/predict/{stockId}")
    public ResponseEntity<Map<String, Object>> predictByStockId(
            @PathVariable Long stockId,
            @RequestParam(required = false) String model,
            @RequestParam(required = false) List<Integer> horizons,
            @RequestParam(required = false) List<Double> thresholds,
            @RequestParam(defaultValue = "30") long timeoutSeconds
    ) {
        ModelRequestDTO req = ModelRequestDTO.builder()
                .stockId(stockId)
                .model(model)
                .horizons(horizons)
                .thresholds(thresholds)
                .build();
        return ResponseEntity.ok(modelPredictionService.predict(req, timeoutSeconds));
    }

    @GetMapping("/predict/ticker/{ticker}")
    public ResponseEntity<Map<String, Object>> predictByTicker(
            @PathVariable String ticker,
            @RequestParam(required = false) String model,
            @RequestParam(required = false) List<Integer> horizons,
            @RequestParam(required = false) List<Double> thresholds,
            @RequestParam(defaultValue = "30") long timeoutSeconds
    ) {
        ModelRequestDTO req = ModelRequestDTO.builder()
                .ticker(ticker)
                .model(model)
                .horizons(horizons)
                .thresholds(thresholds)
                .build();
        return ResponseEntity.ok(modelPredictionService.predict(req, timeoutSeconds));
    }

    @PostMapping("/compare")
    public ResponseEntity<Map<String, Object>> compareAllMethods(
            @RequestBody ModelRequestDTO request,
            @RequestParam(defaultValue = "180") long timeoutSeconds
    ) {
        return ResponseEntity.ok(modelPredictionService.compareAllMethods(request, timeoutSeconds));
    }

    @GetMapping("/compare/{stockId}")
    public ResponseEntity<Map<String, Object>> compareByStockId(
            @PathVariable Long stockId,
            @RequestParam(required = false) List<Integer> horizons,
            @RequestParam(required = false) List<Double> thresholds,
            @RequestParam(defaultValue = "true") boolean includeMetrics,
            @RequestParam(defaultValue = "180") long timeoutSeconds
    ) {
        ModelRequestDTO req = ModelRequestDTO.builder()
                .stockId(stockId)
                .horizons(horizons)
                .thresholds(thresholds)
                .includeMetrics(includeMetrics)
                .build();
        return ResponseEntity.ok(modelPredictionService.compareAllMethods(req, timeoutSeconds));
    }

    @GetMapping("/compare/ticker/{ticker}")
    public ResponseEntity<Map<String, Object>> compareByTicker(
            @PathVariable String ticker,
            @RequestParam(required = false) List<Integer> horizons,
            @RequestParam(required = false) List<Double> thresholds,
            @RequestParam(defaultValue = "true") boolean includeMetrics,
            @RequestParam(defaultValue = "180") long timeoutSeconds
    ) {
        ModelRequestDTO req = ModelRequestDTO.builder()
                .ticker(ticker)
                .horizons(horizons)
                .thresholds(thresholds)
                .includeMetrics(includeMetrics)
                .build();
        return ResponseEntity.ok(modelPredictionService.compareAllMethods(req, timeoutSeconds));
    }

    @GetMapping("/config")
    public ResponseEntity<Map<String, Object>> getConfig(
            @RequestParam(defaultValue = "15") long timeoutSeconds
    ) {
        return ResponseEntity.ok(modelPredictionService.updateOrGetConfig(new ModelRequestDTO(), timeoutSeconds));
    }

    @PostMapping("/config")
    public ResponseEntity<Map<String, Object>> updateConfig(
            @RequestBody ModelRequestDTO request,
            @RequestParam(defaultValue = "15") long timeoutSeconds
    ) {
        return ResponseEntity.ok(modelPredictionService.updateOrGetConfig(request, timeoutSeconds));
    }

    @PostMapping("/train")
    public ResponseEntity<Map<String, Object>> trainModels(
            @RequestBody(required = false) ModelRequestDTO request,
            @RequestParam(defaultValue = "false") boolean waitForCompletion,
            @RequestParam(defaultValue = "300") long timeoutSeconds
    ) {
        Map<String, Object> res = modelPredictionService.triggerTraining(
                request != null ? request : new ModelRequestDTO(),
                waitForCompletion,
                timeoutSeconds
        );
        if (!waitForCompletion) {
            return ResponseEntity.accepted().body(res);
        }
        return ResponseEntity.ok(res);
    }

    @GetMapping("/result/latest")
    public ResponseEntity<Map<String, Object>> getLatestResult() {
        return ResponseEntity.ok(modelPredictionService.getLatestResult());
    }

    @GetMapping("/progress")
    public ResponseEntity<Map<String, Object>> getProgressAndLogs() {
        return ResponseEntity.ok(modelPredictionService.getProgressAndLogs());
    }
}
