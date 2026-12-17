-- Select the database configured in config.yaml before running this script.
CREATE TABLE IF NOT EXISTS `events` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `data` JSON NOT NULL,
  `event_time` VARCHAR(64) NOT NULL,
  `frame_index` INT NOT NULL,
  `activity` VARCHAR(128) NOT NULL,
  `primary_class` VARCHAR(128) NULL,
  `track_id` BIGINT NULL,
  `imglink` TEXT NOT NULL,
  `drone_latitude` DOUBLE NULL,
  `drone_longitude` DOUBLE NULL,
  `drone_altitude` DOUBLE NULL,
  `exclusion` TINYINT(1) NOT NULL DEFAULT 0,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX `idx_event_time` (`event_time`),
  INDEX `idx_activity` (`activity`)
);

CREATE TABLE IF NOT EXISTS `frame_index` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `frame_index` BIGINT NOT NULL,
  `frame_time` VARCHAR(64) NOT NULL,
  `detections` JSON NOT NULL,
  `telemetry` JSON NOT NULL,
  `image_url` TEXT NULL,
  `has_detection` BOOLEAN NOT NULL,
  INDEX `idx_frame_time` (`frame_time`)
);

CREATE TABLE IF NOT EXISTS `alerts` (
  `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
  `rule_id` VARCHAR(128) NOT NULL,
  `severity` VARCHAR(32) NOT NULL,
  `message` TEXT NOT NULL,
  `class_name` VARCHAR(128) NULL,
  `track_id` BIGINT NULL,
  `frame_index` BIGINT NOT NULL,
  `alert_time` VARCHAR(64) NOT NULL,
  `image_url` TEXT NULL,
  `data` JSON NOT NULL,
  INDEX `idx_alert_time` (`alert_time`),
  INDEX `idx_severity` (`severity`)
);
