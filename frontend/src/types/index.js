// Shared frontend type notes:
// InferenceResult: { record_id, batch_id, image_url, result_image_url, mask_image_url, heatmap_image_url, defects, report_url, detector_used, fallback_used, model_info }
// Defect: { defect_id, defect_class, confidence, bbox, area_ratio, defect_count, max_area_px, length_px, aspect_ratio, risk_score, risk_level, suggestion }
// Record: { record_id, batch_id, image_name, defect_type, risk_level, model_id, model_name, record_status, legacy_reason, report_url, created_at }
// RecordSearchResult: { items, total, page, page_size, filters }
// BatchDetail: { batch_id, total, success_count, high_risk_count, risk_level_stats, defect_type_stats, model_stats, items }
// BatchExport: { batch_id, html_report_url, csv_url, record_count, created_at }
// HardCase: { case_id, record_id, case_type, note, corrected_class, artifact_dir, created_at }
