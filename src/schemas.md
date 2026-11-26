# Data Schema: Land Acquisition Projects

| Column | Type | Description |
|---|---|---|
| project_id | text | Unique ID, e.g. LA-0001 |
| project_type | category | Highway / Railway / Irrigation / Power / Industrial |
| state | text | State name (Telangana) |
| district | category | District name |
| land_area_ha | float | Land to be acquired, in hectares |
| affected_families | int | Number of families affected |
| days_since_notification | int | Days since land notification was issued |
| approvals_pending | int | Number of approvals still pending |
| approval_delay_days | int | Total days approvals are delayed |
| compensation_disbursed_pct | float | % of compensation paid (0-100) |
| avg_payment_delay_days | int | Average delay in paying compensation |
| court_cases | int | Number of legal disputes |
| possession_pct | float | % of land physically possessed (0-100) |
| rr_completion_pct | float | Rehabilitation and resettlement progress (0-100) |
| objections_count | int | Number of objections filed |
| dept_response_days | int | Average department response time |
| district_past_delay_rate | float | Historical delay rate of the district (0-1) |
| latitude, longitude | float | Project location (for the GIS map) |
| delayed | 0/1 | **Target**: 1 if the project was delayed |