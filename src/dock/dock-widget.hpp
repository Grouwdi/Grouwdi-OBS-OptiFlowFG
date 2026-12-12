/*
 * Grouwdi-OBS-OptiFlowFG - the OptiFlowFG dock: Game PC FPS with a one-minute history,
 * frames filled, OBS's own frame rate, and the GPU video encoder and optical flow loads.
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#pragma once

#include <QWidget>
#include <QTimer>
#include <QColor>
#include <QString>
#include <vector>

#include "optiflowfg-api.h"

/* Where the dock gets its numbers. In OBS these come from the main plugin DLL and libobs;
 * the preview tool feeds made-up numbers instead. */
struct DockSource {
	/* returns false when the main plugin can't be found */
	bool (*status)(struct optiflowfg_status *st, int gpu) = nullptr;
	void (*loadWatch)(int on) = nullptr;
	double (*obsFps)() = nullptr; /* OBS's own frames per second, 0 if unknown */
	bool (*streaming)() = nullptr; /* the stream is live */
};

class OptiFlowDock : public QWidget {
	Q_OBJECT

public:
	explicit OptiFlowDock(const DockSource &src, QWidget *parent = nullptr);
	~OptiFlowDock() override;

	QSize sizeHint() const override;
	QSize minimumSizeHint() const override;

	int gpu() const { return gpu_; }
	void setGpu(int gpu);
	bool showGraph() const { return showGraph_; }
	void setShowGraph(bool on);

	/* stop reading (OBS is closing) */
	void shutdown();
	/* one refresh, also used by the preview tool */
	void tick();

signals:
	void settingsChanged();

protected:
	void paintEvent(QPaintEvent *event) override;
	void contextMenuEvent(QContextMenuEvent *event) override;
	void showEvent(QShowEvent *event) override;
	void hideEvent(QHideEvent *event) override;

private:
	void setWatching(bool on);
	QColor fpsColor(double fps, double target) const;
	static QColor loadColor(double pct);

	DockSource src_;
	QTimer timer_;
	QTimer idleStop_; /* stops the GPU readings a while after the dock is hidden */
	bool watching_ = false;
	bool stopped_ = false;
	int gpu_ = 0;
	bool showGraph_ = true;

	/* latest readings */
	bool pluginFound_ = false;
	struct optiflowfg_status st_ {};
	double obsFps_ = 0.0;
	bool streaming_ = false;
	double shownLoad_[2] = {0.0, 0.0};
	int ticks_ = 0;
	std::vector<double> history_; /* game PC fps, one sample per half second; NaN = no signal */
};
