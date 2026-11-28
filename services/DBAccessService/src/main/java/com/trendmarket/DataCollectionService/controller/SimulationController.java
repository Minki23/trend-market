package com.trendmarket.DataCollectionService.controller;

import com.trendmarket.DataCollectionService.dto.SimulationRequestDTO;
import com.trendmarket.DataCollectionService.service.SimulationService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/simulations")
@CrossOrigin(origins = "*")
public class SimulationController {

    private final SimulationService simulationService;

    public SimulationController(SimulationService simulationService) {
        this.simulationService = simulationService;
    }

    @PostMapping("/run")
    public ResponseEntity<Map<String, Object>> runSimulation(
            @RequestBody SimulationRequestDTO request,
            @RequestParam(defaultValue = "240") long timeoutSeconds
    ) {
        return ResponseEntity.ok(simulationService.runSimulation(request, timeoutSeconds));
    }

    @PostMapping("/compare")
    public ResponseEntity<Map<String, Object>> compareAllMethodsSimulation(
            @RequestBody SimulationRequestDTO request,
            @RequestParam(defaultValue = "240") long timeoutSeconds
    ) {
        return ResponseEntity.ok(simulationService.compareAllMethodsSimulation(request, timeoutSeconds));
    }

    @GetMapping("/config")
    public ResponseEntity<Map<String, Object>> getConfig(
            @RequestParam(defaultValue = "20") long timeoutSeconds
    ) {
        return ResponseEntity.ok(simulationService.getOrUpdateConfig(new SimulationRequestDTO(), timeoutSeconds));
    }

    @PostMapping("/config")
    public ResponseEntity<Map<String, Object>> updateConfig(
            @RequestBody SimulationRequestDTO request,
            @RequestParam(defaultValue = "20") long timeoutSeconds
    ) {
        return ResponseEntity.ok(simulationService.getOrUpdateConfig(request, timeoutSeconds));
    }

    @GetMapping("/result/latest")
    public ResponseEntity<Map<String, Object>> getLatestResult() {
        return ResponseEntity.ok(simulationService.getLatestSimulationResult());
    }
}
