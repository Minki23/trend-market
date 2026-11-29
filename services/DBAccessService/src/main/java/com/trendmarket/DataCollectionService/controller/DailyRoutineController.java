package com.trendmarket.DataCollectionService.controller;

import com.trendmarket.DataCollectionService.dto.DailyRoutineRequestDTO;
import com.trendmarket.DataCollectionService.service.DailyRoutineService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/daily-routine")
@CrossOrigin(origins = "*")
public class DailyRoutineController {

    private final DailyRoutineService dailyRoutineService;

    public DailyRoutineController(DailyRoutineService dailyRoutineService) {
        this.dailyRoutineService = dailyRoutineService;
    }

    @PostMapping("/run")
    public ResponseEntity<Map<String, Object>> runDailyRoutine(
            @RequestBody(required = false) DailyRoutineRequestDTO request,
            @RequestParam(defaultValue = "0") long timeoutSeconds
    ) {
        return ResponseEntity.ok(
                dailyRoutineService.runDailyRoutine(
                        request != null ? request : new DailyRoutineRequestDTO(),
                        timeoutSeconds
                )
        );
    }

    @GetMapping("/latest")
    public ResponseEntity<Map<String, Object>> getLatestRoutineResult() {
        return ResponseEntity.ok(dailyRoutineService.getLatestRoutineResult());
    }

    @GetMapping("/status")
    public ResponseEntity<Map<String, Object>> getRoutineStatus() {
        return ResponseEntity.ok(dailyRoutineService.getCurrentStatus());
    }
}
