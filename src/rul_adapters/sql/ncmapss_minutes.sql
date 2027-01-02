-- One row per minute of flight: average of the 60 readings of each minute (the data are at 1 Hz).
-- It keeps how the flight conditions change inside a flight and makes the data 60 times smaller.
CREATE TABLE minutes AS
SELECT
    split,
    unit,
    cycle,
    CAST(second // 60 AS INTEGER) AS minute,
    COUNT(*) AS seconds,
    AVG(COLUMNS(* EXCLUDE (split, unit, cycle, second, flight_class, healthy, rul)))
FROM readings
GROUP BY split, unit, cycle, minute
ORDER BY split, unit, cycle, minute;
