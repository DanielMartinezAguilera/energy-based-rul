-- One row per flight. Averages weigh every second of the flight the same.
-- `rul` is counted from the last flight of the unit, because every unit runs to failure;
-- `rul_file` is the value stored in the file, kept to check that both agree.
CREATE TABLE flights AS
SELECT
    split,
    unit,
    cycle,
    COUNT(*) AS seconds,
    MAX(flight_class) AS flight_class,
    MAX(MAX(cycle)) OVER (PARTITION BY split, unit) - cycle AS rul,
    MAX(rul) AS rul_file,
    MIN(healthy) = 1 AS healthy,
    MAX(alt) AS alt_max,
    AVG(COLUMNS(* EXCLUDE (split, unit, cycle, second, flight_class, healthy, rul)))
FROM readings
GROUP BY split, unit, cycle
ORDER BY split, unit, cycle;
