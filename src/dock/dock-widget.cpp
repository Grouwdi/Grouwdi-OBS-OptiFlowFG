/*
 * Grouwdi-OBS-OptiFlowFG - the OptiFlowFG dock (see dock-widget.hpp).
 *
 * Everything is drawn by hand with QPainter so it looks the same in every OBS theme: it
 * takes its base colors from the theme's palette and keeps its own status colors.
 *
 * Copyright (C) 2026 Grouwdi
 * Created by Grouwdi - https://github.com/Grouwdi/Grouwdi-OBS-OptiFlowFG
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 */
#include "dock-widget.hpp"

#include <QPainter>
#include <QPainterPath>
#include <QLinearGradient>
#include <QContextMenuEvent>
#include <QMenu>
#include <QActionGroup>
#include <QFontMetricsF>
#include <cmath>
#include <cstring>
#include <limits>
#include <algorithm>

namespace {

constexpr int kTickMs = 250;           /* 4 refreshes a second */
constexpr int kSampleEvery = 2;        /* history sample every 2 ticks (half a second) */
constexpr size_t kHistory = 120;       /* one minute of history */
constexpr double kLoadMid = 70.0;      /* yellow from 70%, red from 90% */
constexpr double kLoadHigh = 90.0;

const QColor kGood(0x00, 0xC8, 0x53);  /* green  #00C853 */
const QColor kWarn(0xFF, 0xC4, 0x00);  /* amber  #FFC400 */
const QColor kBad(0xFF, 0x3B, 0x30);   /* red    #FF3B30 */

QColor mix(const QColor &a, const QColor &b, double t)
{
	return QColor::fromRgbF(float(a.redF() + (b.redF() - a.redF()) * t), float(a.greenF() + (b.greenF() - a.greenF()) * t),
				float(a.blueF() + (b.blueF() - a.blueF()) * t), float(a.alphaF() + (b.alphaF() - a.alphaF()) * t));
}

QColor withAlpha(QColor c, double a)
{
	c.setAlphaF(float(a));
	return c;
}

QFont pxFont(const QFont &base, double px, int weight, double spacing = 0.0)
{
	QFont f(base);
	f.setPixelSize(std::max(1, int(std::lround(px))));
	f.setWeight(QFont::Weight(weight));
	if (spacing != 0.0)
		f.setLetterSpacing(QFont::AbsoluteSpacing, spacing);
	f.setStyleStrategy(QFont::PreferAntialias);
	return f;
}

QString fmtFps(double v)
{
	return QString::number(int(std::lround(v)));
}

} // namespace

OptiFlowDock::OptiFlowDock(const DockSource &src, QWidget *parent) : QWidget(parent), src_(src)
{
	setAttribute(Qt::WA_OpaquePaintEvent, false);
	setMouseTracking(false);
	history_.reserve(kHistory);
	timer_.setInterval(kTickMs);
	connect(&timer_, &QTimer::timeout, this, &OptiFlowDock::tick);
	/* a dock behind another dock's tab is hidden and shown on every tab switch: keep the GPU
	 * readings going for a while so that doesn't stop and restart them each time */
	idleStop_.setSingleShot(true);
	idleStop_.setInterval(30000);
	connect(&idleStop_, &QTimer::timeout, this, [this]() { setWatching(false); });
}

OptiFlowDock::~OptiFlowDock()
{
	shutdown();
}

QSize OptiFlowDock::sizeHint() const
{
	return QSize(300, showGraph_ ? 376 : 300);
}

QSize OptiFlowDock::minimumSizeHint() const
{
	return QSize(230, showGraph_ ? 376 : 300);
}

void OptiFlowDock::setGpu(int gpu)
{
	if (gpu < 0)
		gpu = 0;
	if (gpu == gpu_)
		return;
	gpu_ = gpu;
	shownLoad_[0] = shownLoad_[1] = 0.0;
	emit settingsChanged();
	update();
}

void OptiFlowDock::setShowGraph(bool on)
{
	if (on == showGraph_)
		return;
	showGraph_ = on;
	updateGeometry();
	emit settingsChanged();
	update();
}

void OptiFlowDock::setWatching(bool on)
{
	if (on == watching_)
		return;
	if (src_.loadWatch && pluginFound_)
		src_.loadWatch(on ? 1 : 0);
	/* only count as watching if the call was really made */
	watching_ = on && src_.loadWatch && pluginFound_;
}

void OptiFlowDock::shutdown()
{
	if (stopped_)
		return;
	stopped_ = true;
	timer_.stop();
	idleStop_.stop();
	setWatching(false);
}

void OptiFlowDock::showEvent(QShowEvent *event)
{
	QWidget::showEvent(event);
	if (stopped_)
		return;
	idleStop_.stop();
	tick();
	timer_.start();
}

void OptiFlowDock::hideEvent(QHideEvent *event)
{
	QWidget::hideEvent(event);
	timer_.stop();
	if (!stopped_)
		idleStop_.start(); /* nothing polls the GPU once the dock has been closed a while */
}

void OptiFlowDock::tick()
{
	if (stopped_)
		return;

	struct optiflowfg_status st;
	std::memset(&st, 0, sizeof(st));
	st.size = sizeof(st);
	pluginFound_ = src_.status && src_.status(&st, gpu_);
	if (pluginFound_) {
		st_ = st;
		if (!watching_ && isVisible())
			setWatching(true);
	} else {
		std::memset(&st_, 0, sizeof(st_));
		watching_ = false;
	}
	obsFps_ = src_.obsFps ? src_.obsFps() : 0.0;
	streaming_ = src_.streaming && src_.streaming();

	for (int k = 0; k < 2; k++) {
		double target = st_.have_load[k] ? double(st_.load[k]) : 0.0;
		shownLoad_[k] += (target - shownLoad_[k]) * 0.5;
		if (std::fabs(target - shownLoad_[k]) < 0.25)
			shownLoad_[k] = target;
	}

	if (++ticks_ % kSampleEvery == 0) {
		if (history_.size() >= kHistory)
			history_.erase(history_.begin());
		history_.push_back(st_.have_fps ? st_.real_fps : std::numeric_limits<double>::quiet_NaN());
	}
	update();
}

QColor OptiFlowDock::fpsColor(double fps, double target) const
{
	if (target <= 0.0)
		target = 60.0;
	if (fps >= target - 1.5)
		return kGood;
	if (fps >= target * 0.85) /* amber reads poorly on a light theme, so darken it there */
		return palette().color(QPalette::Window).lightnessF() < 0.5 ? kWarn : kWarn.darker(125);
	return kBad;
}

QColor OptiFlowDock::loadColor(double pct)
{
	if (pct >= kLoadHigh)
		return kBad;
	if (pct >= kLoadMid)
		return kWarn;
	return kGood;
}

void OptiFlowDock::contextMenuEvent(QContextMenuEvent *event)
{
	QMenu menu(this);
	QAction *graph = menu.addAction(QStringLiteral("Show 1-minute history"));
	graph->setCheckable(true);
	graph->setChecked(showGraph_);
	connect(graph, &QAction::toggled, this, &OptiFlowDock::setShowGraph);

	int count = st_.gpu_count;
	if (count > 1) {
		menu.addSeparator();
		QMenu *gpus = menu.addMenu(QStringLiteral("GPU for the load bars"));
		auto *group = new QActionGroup(gpus);
		for (int i = 0; i < count && i < 8; i++) {
			struct optiflowfg_status tmp;
			std::memset(&tmp, 0, sizeof(tmp));
			tmp.size = sizeof(tmp);
			QString name = QStringLiteral("GPU %1").arg(i);
			if (src_.status && src_.status(&tmp, i) && tmp.gpu_name[0])
				name = QStringLiteral("%1: %2").arg(i).arg(QString::fromUtf8(tmp.gpu_name));
			QAction *a = gpus->addAction(name);
			a->setCheckable(true);
			a->setChecked(i == gpu_);
			group->addAction(a);
			connect(a, &QAction::triggered, this, [this, i]() { setGpu(i); });
		}
	}
	menu.exec(event->globalPos());
}

void OptiFlowDock::paintEvent(QPaintEvent *)
{
	QPainter p(this);
	p.setRenderHint(QPainter::Antialiasing, true);
	p.setRenderHint(QPainter::TextAntialiasing, true);

	const QPalette pal = palette();
	const QColor bg = pal.color(QPalette::Window);
	const QColor fg = pal.color(QPalette::WindowText);
	const bool dark = bg.lightnessF() < 0.5;
	const QColor card = mix(bg, fg, dark ? 0.045 : 0.035);
	const QColor line = withAlpha(fg, dark ? 0.10 : 0.12);
	const QColor muted = withAlpha(fg, 0.58);
	const QColor faint = withAlpha(fg, 0.38);
	const QColor track = withAlpha(fg, dark ? 0.10 : 0.12);
	const QFont base = font();

	const double W = width();
	const double pad = 12.0;
	const double inner = 14.0;
	const double radius = 10.0;

	p.fillRect(rect(), bg);

	const double target = obsFps_ > 1.0 ? obsFps_ : 60.0;
	const bool live = pluginFound_ && st_.have_fps;
	const double fps = live ? st_.real_fps : 0.0;
	const QColor accent = live ? fpsColor(fps, target) : faint;

	/* ---------------- card 1: game PC fps ---------------- */
	const double graphH = showGraph_ ? 64.0 : 0.0;
	const double card1H = inner + 16 + 8 + 46 + 10 + (showGraph_ ? graphH + 12 : 0) + 24 + inner - 6;
	QRectF c1(pad, pad, W - 2 * pad, card1H);
	{
		QPainterPath path;
		path.addRoundedRect(c1, radius, radius);
		p.fillPath(path, card);
		p.setPen(QPen(line, 1.0));
		p.drawPath(path);
	}
	double x = c1.left() + inner;
	double y = c1.top() + inner;
	const double cw = c1.width() - 2 * inner;

	/* header: title + status pill */
	p.setFont(pxFont(base, 11, QFont::DemiBold, 1.2));
	p.setPen(muted);
	p.drawText(QRectF(x, y, cw, 16), Qt::AlignLeft | Qt::AlignVCenter, QStringLiteral("GAME PC FPS"));

	{
		/* the pill is the stream's state: LIVE only while streaming */
		const bool onAir = pluginFound_ && streaming_;
		QString pill = !pluginFound_ ? QStringLiteral("PLUGIN NOT FOUND") : onAir ? QStringLiteral("LIVE") : QStringLiteral("OFFLINE");
		QColor pc = onAir ? kGood : faint;
		QFont pf = pxFont(base, 10, QFont::Bold, 0.8);
		QFontMetricsF fm(pf);
		double tw = fm.horizontalAdvance(pill);
		double ph = 18, pw = tw + 22;
		QRectF pr(x + cw - pw, y - 1, pw, ph);
		QPainterPath pp;
		pp.addRoundedRect(pr, ph / 2, ph / 2);
		p.fillPath(pp, withAlpha(pc, onAir ? 0.16 : 0.12));
		p.setPen(Qt::NoPen);
		p.setBrush(pc);
		p.drawEllipse(QPointF(pr.left() + 9, pr.center().y()), 3.0, 3.0);
		p.setBrush(Qt::NoBrush);
		p.setFont(pf);
		p.setPen(onAir ? pc : muted);
		p.drawText(QRectF(pr.left() + 15, pr.top(), pw - 19, ph), Qt::AlignLeft | Qt::AlignVCenter, pill);
	}
	y += 16 + 8;

	/* big number + side stats */
	{
		QFont big = pxFont(base, 44, QFont::Bold);
		QFont unit = pxFont(base, 14, QFont::DemiBold);
		QString num = live ? fmtFps(fps) : QStringLiteral("--");
		QFontMetricsF bm(big);
		double nw = bm.horizontalAdvance(num);
		double baseline = y + 40;
		p.setFont(big);
		p.setPen(live ? accent : faint);
		p.drawText(QPointF(x - 1, baseline), num);
		p.setFont(unit);
		p.setPen(muted);
		p.drawText(QPointF(x + nw + 6, baseline), QStringLiteral("fps"));

		/* right side: two small stats, right-aligned */
		QFont lab = pxFont(base, 11, QFont::Normal);
		QFont val = pxFont(base, 13, QFont::DemiBold);
		double colW = std::min(150.0, cw * 0.5);
		QRectF r1(x + cw - colW, y + 4, colW, 17);
		QRectF r2(x + cw - colW, y + 24, colW, 17);
		auto stat = [&](const QRectF &r, const QString &label, const QString &value) {
			p.setFont(val);
			p.setPen(fg);
			QFontMetricsF vm(val);
			double vw = vm.horizontalAdvance(value);
			p.drawText(r, Qt::AlignRight | Qt::AlignVCenter, value);
			p.setFont(lab);
			p.setPen(muted);
			p.drawText(QRectF(r.left(), r.top(), r.width() - vw - 8, r.height()), Qt::AlignRight | Qt::AlignVCenter,
				   label);
		};
		stat(r1, QStringLiteral("Filled"),
		     live ? QStringLiteral("%1/s").arg(QString::number(st_.filled_fps, 'f', st_.filled_fps < 9.95 ? 1 : 0))
			  : QStringLiteral("--"));
		stat(r2, QStringLiteral("OBS"), obsFps_ > 0.0 ? QStringLiteral("%1 fps").arg(fmtFps(obsFps_)) : QStringLiteral("--"));
	}
	y += 46 + 10;

	/* history graph */
	if (showGraph_) {
		QRectF g(x, y, cw, graphH);
		QPainterPath gp;
		gp.addRoundedRect(g, 6, 6);
		p.fillPath(gp, withAlpha(fg, dark ? 0.035 : 0.03));

		double top = std::ceil(target + 2.0);
		double lo = target;
		for (double v : history_)
			if (!std::isnan(v))
				lo = std::min(lo, v);
		double bottom = std::max(0.0, std::floor((lo - 6.0) / 10.0) * 10.0);
		if (top - bottom < 12.0)
			bottom = std::max(0.0, top - 12.0);
		const QRectF plot = g.adjusted(0, 6, 0, -4);
		auto yOf = [&](double v) {
			double t = (v - bottom) / (top - bottom);
			t = std::clamp(t, 0.0, 1.0);
			return plot.bottom() - t * plot.height();
		};
		const double step = plot.width() / double(kHistory - 1);
		auto xOf = [&](size_t i) {
			/* newest sample on the right edge */
			return plot.right() - double(history_.size() - 1 - i) * step;
		};

		/* target line */
		p.save();
		p.setClipPath(gp);
		QPen dash(withAlpha(fg, 0.22), 1.0, Qt::DashLine);
		dash.setDashPattern({3, 4});
		p.setPen(dash);
		double ty = yOf(target);
		p.drawLine(QPointF(plot.left(), ty), QPointF(plot.right(), ty));

		/* area + line, split into runs where there was a signal */
		size_t i = 0;
		while (i < history_.size()) {
			while (i < history_.size() && std::isnan(history_[i]))
				i++;
			size_t s = i;
			while (i < history_.size() && !std::isnan(history_[i]))
				i++;
			if (i - s < 2)
				continue;
			QPainterPath pl;
			pl.moveTo(xOf(s), yOf(history_[s]));
			for (size_t j = s + 1; j < i; j++)
				pl.lineTo(xOf(j), yOf(history_[j]));
			QPainterPath area = pl;
			area.lineTo(xOf(i - 1), plot.bottom() + 4);
			area.lineTo(xOf(s), plot.bottom() + 4);
			area.closeSubpath();
			QLinearGradient lg(0, plot.top(), 0, plot.bottom());
			lg.setColorAt(0.0, withAlpha(accent, 0.30));
			lg.setColorAt(1.0, withAlpha(accent, 0.0));
			p.fillPath(area, lg);
			p.setPen(QPen(accent, 2.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
			p.drawPath(pl);
		}
		p.restore();

		/* scale labels */
		p.setFont(pxFont(base, 10, QFont::Normal));
		p.setPen(faint);
		p.drawText(QRectF(g.left() + 6, ty - 13, 40, 12), Qt::AlignLeft | Qt::AlignVCenter, fmtFps(target));
		y += graphH + 12;
	}

	/* footnote under the number */
	{
		p.setFont(pxFont(base, 11, QFont::Normal));
		p.setPen(muted);
		QString note;
		if (!pluginFound_)
			note = QStringLiteral("Install or update Grouwdi OBS OptiFlowFG");
		else if (!live)
			note = QStringLiteral("Waiting for Motion Smoother");
		else if (fps >= target - 1.5)
			note = QStringLiteral("Every frame is arriving from the game PC");
		else
			note = QStringLiteral("%1 frames/s missing \u00b7 filled by OptiFlowFG").arg(fmtFps(std::max(0.0, target - fps)));
		QFontMetricsF nm(p.font());
		p.drawText(QRectF(x, y, cw, 16), Qt::AlignLeft | Qt::AlignVCenter, nm.elidedText(note, Qt::ElideRight, cw));
	}

	/* ---------------- card 2: GPU engines ---------------- */
	const double c2top = c1.bottom() + 10;
	QRectF c2(pad, c2top, W - 2 * pad, inner + 16 + 8 + 2 * 46 + inner - 8);
	{
		QPainterPath path;
		path.addRoundedRect(c2, radius, radius);
		p.fillPath(path, card);
		p.setPen(QPen(line, 1.0));
		p.drawPath(path);
	}
	x = c2.left() + inner;
	y = c2.top() + inner;
	p.setFont(pxFont(base, 11, QFont::DemiBold, 1.2));
	p.setPen(muted);
	p.drawText(QRectF(x, y, cw * 0.45, 16), Qt::AlignLeft | Qt::AlignVCenter, QStringLiteral("GPU LOAD"));
	{
		QString gname = QString::fromUtf8(st_.gpu_name).trimmed();
		gname.remove(QStringLiteral("NVIDIA GeForce "));
		gname.remove(QStringLiteral("NVIDIA "));
		p.setFont(pxFont(base, 11, QFont::Normal));
		p.setPen(faint);
		QFontMetricsF gm(p.font());
		p.drawText(QRectF(x + cw * 0.4, y, cw * 0.6, 16), Qt::AlignRight | Qt::AlignVCenter,
			   gm.elidedText(gname, Qt::ElideRight, cw * 0.6));
	}
	y += 16 + 8;

	static const char *names[2] = {"Video encoder", "Optical flow"};
	for (int k = 0; k < 2; k++) {
		bool have = pluginFound_ && st_.have_load[k];
		double pct = have ? shownLoad_[k] : 0.0;
		QColor bc = have ? loadColor(have ? double(st_.load[k]) : 0.0) : faint;

		p.setFont(pxFont(base, 12, QFont::Normal));
		p.setPen(fg);
		p.drawText(QRectF(x, y, cw * 0.7, 16), Qt::AlignLeft | Qt::AlignVCenter, QString::fromUtf8(names[k]));
		p.setFont(pxFont(base, 12, QFont::DemiBold));
		p.setPen(have ? fg : faint);
		p.drawText(QRectF(x + cw * 0.5, y, cw * 0.5, 16), Qt::AlignRight | Qt::AlignVCenter,
			   have ? QStringLiteral("%1%").arg(int(std::lround(double(st_.load[k])))) : QStringLiteral("--"));

		QRectF bar(x, y + 22, cw, 14);
		QPainterPath tp;
		tp.addRoundedRect(bar, 7, 7);
		p.fillPath(tp, track);
		/* tick marks at the warning thresholds */
		p.setPen(QPen(withAlpha(fg, 0.18), 1.0));
		for (double th : {kLoadMid, kLoadHigh}) {
			double tx = std::round(bar.left() + bar.width() * th / 100.0) + 0.5;
			p.drawLine(QPointF(tx, bar.top() - 2), QPointF(tx, bar.top() - 0.5));
		}
		if (have && pct > 0.2) {
			QRectF fill = bar;
			fill.setWidth(std::max(bar.height(), bar.width() * std::clamp(pct, 0.0, 100.0) / 100.0));
			QPainterPath fp;
			fp.addRoundedRect(fill, 7, 7);
			QLinearGradient lg(fill.topLeft(), fill.topRight());
			lg.setColorAt(0.0, withAlpha(bc, 0.75));
			lg.setColorAt(1.0, bc);
			p.fillPath(fp, lg);
		}
		y += 46;
	}
}
