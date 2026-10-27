// script.js — Smart Mirror dashboard: clock, status, weather, and schedule.

const timeEl = document.getElementById('time');
const dateEl = document.getElementById('date');
const greetingEl = document.getElementById('greeting');
const userNameEl = document.getElementById('user-name');
const esp32DotEl = document.getElementById('esp32-dot');
const esp32StatusEl = document.getElementById('esp32-status');
const cameraDotEl = document.getElementById('camera-dot');
const cameraStatusEl = document.getElementById('camera-status');
const privacyBannerEl = document.getElementById('privacy-banner');

// Weather elements
const weatherTempEl = document.getElementById('weather-temp');
const weatherIconEl = document.getElementById('weather-icon');
const weatherConditionEl = document.getElementById('weather-condition');
const weatherRangeEl = document.getElementById('weather-range');
const weatherCityEl = document.getElementById('weather-city');

// Calendar elements
const calendarEventsEl = document.getElementById('calendar-events');

let currentUserId = null;
let currentRecommendationItems = [];
let lastGestureSequence = 0;

// Voice and Camera Feed State Flags (declared at top to prevent TDZ)
let _currentVoiceState = 'idle';
let _voicePollTimer = null;
let _cameraFeedActive = true;
let _cameraFeedRunning = false;

// Network server time synchronization (compensates for Pi RTC absence and network time gaps)
let serverTimeOffset = 0;
let hasServerTime = false;

function syncServerTime(serverEpoch) {
  if (serverEpoch && typeof serverEpoch === 'number') {
    const wasSynced = hasServerTime;
    serverTimeOffset = serverEpoch - Date.now();
    hasServerTime = true;
    if (!wasSynced) {
      currentViewDate = getNow();
      selectedCalendarDate = getNow();
      renderMiniCalendar();
    }
    updateClock();
    updateGreeting();
  }
}

function getNow() {
  return hasServerTime ? new Date(Date.now() + serverTimeOffset) : new Date();
}

const WEATHER_ICONS = {
  'clear': { day: '☀️', night: '🌙' },
  'partly-cloudy': { day: '⛅', night: '☁️' },
  'cloudy': { day: '☁️', night: '☁️' },
  'fog': { day: '🌫️', night: '🌫️' },
  'drizzle': { day: '🌦️', night: '🌧️' },
  'rain': { day: '🌧️', night: '🌧️' },
  'showers': { day: '🌧️', night: '🌧️' },
  'thunderstorm': { day: '⛈️', night: '⛈️' },
  'snow': { day: '🌨️', night: '🌨️' },
};

function renderWeatherSvg(icon, isDay) {
  const sunColor = '#f59e0b';
  const moonColor = '#cbd5e1';
  const cloudColor = '#94a3b8';
  const rainColor = '#38bdf8';
  const strokeW = 1.8;

  switch (icon) {
    case 'clear':
      if (isDay) {
        return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="${sunColor}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
          <circle cx="12" cy="12" r="4.5" fill="rgba(245, 158, 11, 0.2)"></circle>
          <line x1="12" y1="1" x2="12" y2="3.5"></line>
          <line x1="12" y1="20.5" x2="12" y2="23"></line>
          <line x1="4.22" y1="4.22" x2="5.99" y2="5.99"></line>
          <line x1="18.01" y1="18.01" x2="19.78" y2="19.78"></line>
          <line x1="1" y1="12" x2="3.5" y2="12"></line>
          <line x1="20.5" y1="12" x2="23" y2="12"></line>
          <line x1="4.22" y1="19.78" x2="5.99" y2="18.01"></line>
          <line x1="18.01" y1="5.99" x2="19.78" y2="4.22"></line>
        </svg>`;
      } else {
        return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="${moonColor}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" fill="rgba(203, 213, 225, 0.15)"></path>
        </svg>`;
      }
    case 'partly-cloudy':
      return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
        <path stroke="${sunColor}" d="M12 2v2M4.93 4.93l1.41 1.41M20 12h2M19.07 4.93l-1.41 1.41M15.5 8a4.5 4.5 0 0 0-4.5 4.5"></path>
        <path stroke="${cloudColor}" d="M17.5 19H9a5 5 0 0 1-.5-9.97 6 6 0 0 1 11.45 2.47A3.5 3.5 0 0 1 17.5 19z" fill="rgba(148,163,184,0.2)"></path>
      </svg>`;
    case 'cloudy':
      return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="${cloudColor}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
        <path d="M18 10h-1.26A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z" fill="rgba(148,163,184,0.2)"></path>
      </svg>`;
    case 'drizzle':
    case 'rain':
    case 'showers':
      return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
        <path stroke="${cloudColor}" d="M20 16.58A5 5 0 0 0 18 7h-1.26A8 8 0 1 0 4 15.25" fill="rgba(148,163,184,0.15)"></path>
        <line stroke="${rainColor}" x1="8" y1="19" x2="8" y2="22"></line>
        <line stroke="${rainColor}" x1="12" y1="17" x2="12" y2="22"></line>
        <line stroke="${rainColor}" x1="16" y1="19" x2="16" y2="22"></line>
      </svg>`;
    case 'thunderstorm':
      return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
        <path stroke="${cloudColor}" d="M19 16.9A5 5 0 0 0 18 7h-1.26a8 8 0 1 0-11.62 9" fill="rgba(148,163,184,0.15)"></path>
        <polyline stroke="${sunColor}" points="13 11 9 17 15 17 11 23"></polyline>
      </svg>`;
    case 'snow':
      return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
        <path stroke="${cloudColor}" d="M20 17.58A5 5 0 0 0 18 8h-1.26A8 8 0 1 0 4 16.25"></path>
        <line stroke="#e2e8f0" x1="8" y1="19" x2="8.01" y2="19"></line>
        <line stroke="#e2e8f0" x1="12" y1="21" x2="12.01" y2="21"></line>
        <line stroke="#e2e8f0" x1="16" y1="19" x2="16.01" y2="19"></line>
      </svg>`;
    case 'fog':
      return `<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="${cloudColor}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block; vertical-align:middle;">
        <line x1="4" y1="8" x2="20" y2="8"></line>
        <line x1="2" y1="12" x2="22" y2="12"></line>
        <line x1="5" y1="16" x2="19" y2="16"></line>
      </svg>`;
    default:
      return isDay ? renderWeatherSvg('clear', true) : renderWeatherSvg('clear', false);
  }
}

function renderCategorySvg(category, size = 30) {
  const cat = (category || '').toLowerCase();
  const color = '#e2e8f0';
  const strokeW = 1.8;

  if (cat === 'top') {
    return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round">
      <path d="M20.38 3.46L16 2a4 4 0 0 1-8 0L3.62 3.46a2 2 0 0 0-1.34 2.23l.58 3.47a1 1 0 0 0 .99.84H6v10a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V10h2.15a1 1 0 0 0 .99-.84l.58-3.47a2 2 0 0 0-1.34-2.23z"></path>
    </svg>`;
  } else if (cat === 'bottom') {
    return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round">
      <path d="M6 3h12v4l-2 14h-3l-1-9-1 9H8L6 7V3z"></path>
      <line x1="6" y1="7" x2="18" y2="7"></line>
    </svg>`;
  } else if (cat === 'footwear') {
    return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round">
      <path d="M3 17h18l-1.5-5H14l-2-4H5a2 2 0 0 0-2 2v7z"></path>
      <line x1="3" y1="17" x2="21" y2="17"></line>
      <line x1="3" y1="20" x2="21" y2="20"></line>
    </svg>`;
  } else if (cat === 'outerwear') {
    return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round">
      <path d="M20.38 3.46L16 2a4 4 0 0 1-8 0L3.62 3.46a2 2 0 0 0-1.34 2.23l.58 3.47a1 1 0 0 0 .99.84H6v10a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V10h2.15a1 1 0 0 0 .99-.84l.58-3.47a2 2 0 0 0-1.34-2.23z"></path>
      <line x1="12" y1="6" x2="12" y2="22"></line>
      <path d="M12 6l-3 4"></path>
      <path d="M12 6l3 4"></path>
    </svg>`;
  } else if (cat === 'accessory') {
    return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="12" r="6"></circle>
      <polyline points="12 9 12 12 13.5 13.5"></polyline>
      <path d="M16 17.5l-.3 3.5a2 2 0 0 1-2 1.8H10.3a2 2 0 0 1-2-1.8L8 17.5"></path>
      <path d="M8 6.5l.3-3.5a2 2 0 0 1 2-1.8h3.4a2 2 0 0 1 2 1.8l.3 3.5"></path>
    </svg>`;
  }
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round">
    <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon>
  </svg>`;
}

function updateClock() {
  const now = getNow();
  const hours = String(now.getHours()).padStart(2, '0');
  const minutes = String(now.getMinutes()).padStart(2, '0');
  timeEl.textContent = `${hours}:${minutes}`;

  const days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
  const months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  dateEl.textContent = `${days[now.getDay()]}, ${now.getDate()} ${months[now.getMonth()]}`;
}

function updateGreeting() {
  const hour = getNow().getHours();
  let text;
  if (hour < 5) text = 'Still up?';
  else if (hour < 12) text = 'Good morning.';
  else if (hour < 17) text = 'Good afternoon.';
  else if (hour < 21) text = 'Good evening.';
  else text = 'Good night.';
  greetingEl.textContent = text;
}

async function updateWeather() {
  if (!weatherTempEl) return;
  try {
    const res = await fetch('/api/weather?_t=' + Date.now());
    const data = await res.json();

    weatherTempEl.textContent = `${data.temperature}°`;
    weatherConditionEl.textContent = data.condition || 'Clear';
    weatherCityEl.textContent = data.city || 'Mohali, Punjab';

    if (data.high !== null && data.low !== null) {
      weatherRangeEl.textContent = `H: ${data.high}° L: ${data.low}°`;
    } else {
      weatherRangeEl.textContent = `${data.humidity}% Humidity`;
    }

    weatherIconEl.innerHTML = renderWeatherSvg(data.icon, data.is_day);
  } catch (err) {
    weatherConditionEl.textContent = 'Weather offline';
    weatherIconEl.innerHTML = renderWeatherSvg('clear', true);
  }
}

// Phone-style Mini Calendar state
let currentViewDate = new Date();
let selectedCalendarDate = new Date();
let cachedCalendarEvents = [];

function renderMiniCalendar() {
  const monthNameEl = document.getElementById('cal-month-name');
  const yearNumEl = document.getElementById('cal-year-num');
  const gridEl = document.getElementById('cal-days-grid');
  if (!gridEl) return;

  const year = currentViewDate.getFullYear();
  const month = currentViewDate.getMonth(); // 0-indexed

  const monthNames = [
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December'
  ];

  if (monthNameEl) monthNameEl.textContent = monthNames[month];
  if (yearNumEl) yearNumEl.textContent = year;

  // First day of month & days count
  const firstDayIndex = new Date(year, month, 1).getDay(); // 0 = Sun
  const daysInMonth = new Date(year, month + 1, 0).getDate();
  const daysInPrevMonth = new Date(year, month, 0).getDate();

  const today = getNow();
  const isCurrentMonth = today.getFullYear() === year && today.getMonth() === month;
  const isSelectedMonth = selectedCalendarDate.getFullYear() === year && selectedCalendarDate.getMonth() === month;

  // Track days with events
  const eventDays = new Set();
  if (cachedCalendarEvents && cachedCalendarEvents.length > 0) {
    cachedCalendarEvents.forEach(evt => {
      if (evt.date) {
        const d = new Date(evt.date);
        if (!isNaN(d.getTime()) && d.getFullYear() === year && d.getMonth() === month) {
          eventDays.add(d.getDate());
        }
      } else {
        // Daily schedule items apply to today
        if (isCurrentMonth) {
          eventDays.add(today.getDate());
        }
      }
    });
  }

  let html = '';

  // Previous month trailing days
  for (let i = firstDayIndex - 1; i >= 0; i--) {
    const dNum = daysInPrevMonth - i;
    html += `<div class="cal-day-cell other-month">${dNum}</div>`;
  }

  // Current month days
  for (let d = 1; d <= daysInMonth; d++) {
    const isToday = isCurrentMonth && d === today.getDate();
    const isSelected = isSelectedMonth && d === selectedCalendarDate.getDate();
    const hasEvent = eventDays.has(d);

    let classes = ['cal-day-cell'];
    if (isToday) classes.push('today');
    if (isSelected && !isToday) classes.push('selected');
    if (hasEvent) classes.push('has-event');

    html += `<div class="${classes.join(' ')}" onclick="selectCalendarDate(${year}, ${month}, ${d})">${d}</div>`;
  }

  // Next month leading days (fill grid to multiple of 7)
  const totalCells = firstDayIndex + daysInMonth;
  const trailing = (totalCells % 7 === 0) ? 0 : 7 - (totalCells % 7);
  for (let n = 1; n <= trailing; n++) {
    html += `<div class="cal-day-cell other-month">${n}</div>`;
  }

  gridEl.innerHTML = html;
}

function prevMonth() {
  currentViewDate.setMonth(currentViewDate.getMonth() - 1);
  renderMiniCalendar();
}

function nextMonth() {
  currentViewDate.setMonth(currentViewDate.getMonth() + 1);
  renderMiniCalendar();
}

function goToToday() {
  currentViewDate = getNow();
  selectedCalendarDate = getNow();
  updateCalendar(currentUserId);
}

function selectCalendarDate(year, month, day) {
  selectedCalendarDate = new Date(year, month, day);
  updateCalendar(currentUserId);
}

function displayAgendaForSelectedDate() {
  const agendaLabelEl = document.getElementById('cal-agenda-label');
  const eventsContainer = document.getElementById('calendar-events');
  if (!eventsContainer) return;

  const today = getNow();
  const isToday = selectedCalendarDate.getFullYear() === today.getFullYear() &&
                  selectedCalendarDate.getMonth() === today.getMonth() &&
                  selectedCalendarDate.getDate() === today.getDate();

  if (agendaLabelEl) {
    if (isToday) {
      agendaLabelEl.textContent = "Today's Schedule";
    } else {
      const monthShort = selectedCalendarDate.toLocaleString('default', { month: 'short' });
      agendaLabelEl.textContent = `Schedule · ${monthShort} ${selectedCalendarDate.getDate()}`;
    }
  }

  // Filter events for selected date
  const eventsToShow = isToday
    ? cachedCalendarEvents
    : cachedCalendarEvents.filter(e => {
        if (!e.date) return false;
        const d = new Date(e.date);
        return d.getFullYear() === selectedCalendarDate.getFullYear() &&
               d.getMonth() === selectedCalendarDate.getMonth() &&
               d.getDate() === selectedCalendarDate.getDate();
      });

  if (!eventsToShow || eventsToShow.length === 0) {
    eventsContainer.innerHTML = '<div class="calendar-empty">No events scheduled</div>';
    return;
  }

  eventsContainer.innerHTML = eventsToShow.map(evt => `
    <div class="calendar-item">
      <span class="calendar-title">${escapeHtml(evt.title)}</span>
      <span class="calendar-time">${escapeHtml(evt.time || 'Today')}</span>
    </div>
  `).join('');
}

async function updateCalendar(userId) {
  try {
    const targetUser = userId || currentUserId || '';
    const dateStr = selectedCalendarDate
      ? `${selectedCalendarDate.getFullYear()}-${String(selectedCalendarDate.getMonth() + 1).padStart(2, '0')}-${String(selectedCalendarDate.getDate()).padStart(2, '0')}`
      : (new Date()).toISOString().split('T')[0];
    const url = targetUser
      ? `/api/calendar?user_id=${encodeURIComponent(targetUser)}&date=${encodeURIComponent(dateStr)}`
      : `/api/calendar?date=${encodeURIComponent(dateStr)}`;
    const res = await fetch(url);
    const data = await res.json();

    cachedCalendarEvents = data.events || [];
    renderMiniCalendar();
    displayAgendaForSelectedDate();
  } catch (err) {
    const eventsContainer = document.getElementById('calendar-events');
    if (eventsContainer) {
      eventsContainer.innerHTML = '<div class="calendar-empty">Schedule unavailable</div>';
    }
  }
}

function escapeHtml(str) {
  if (!str) return '';
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

async function updateStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();

    if (data.server_time) {
      syncServerTime(data.server_time);
    }

    const newUserId = data.user.id || (data.user.name || '').toLowerCase().replace(/\s+/g, '_');
    userNameEl.textContent = data.user.name;

    // If active user switched, refresh calendar immediately
    if (newUserId && newUserId !== currentUserId) {
      currentUserId = newUserId;
      updateCalendar(currentUserId);
      updateOutfit(currentUserId);
    }

    // Privacy mode takes visual precedence — banner shows whenever active.
    privacyBannerEl.style.display = data.privacy_mode ? 'block' : 'none';
    const cameraWidget = document.getElementById('camera-preview-widget');
    if (cameraWidget) {
      if (data.privacy_mode) {
        cameraWidget.style.opacity = '0.3';
        cameraWidget.style.filter = 'grayscale(1)';
      } else {
        cameraWidget.style.opacity = '1';
        cameraWidget.style.filter = 'none';
      }
    }
    if (data.gesture) applyGesture(data.gesture.action, data.gesture.sequence);

    // QR Registration Overlay — shown when camera detects an unregistered face
    const qrOverlay = document.getElementById('qr-register-overlay');
    const qrContainer = document.getElementById('qr-code-container');
    const qrCountdown = document.getElementById('qr-countdown');

    if (data.qr_register && data.qr_register.show && !data.privacy_mode) {
      if (qrOverlay.style.display === 'none') {
        // First time showing — generate QR code
        qrContainer.innerHTML = '';
        if (typeof QRCode !== 'undefined') {
          new QRCode(qrContainer, {
            text: data.qr_register.url,
            width: 200,
            height: 200,
            colorDark: '#000000',
            colorLight: '#ffffff',
            correctLevel: QRCode.CorrectLevel.M
          });
        }
        qrOverlay.style.display = 'flex';
        qrOverlay.style.animation = 'qrFadeIn 0.4s ease';
      }
      if (qrCountdown) qrCountdown.textContent = data.qr_register.expires_in;
    } else {
      if (qrOverlay && qrOverlay.style.display !== 'none') {
        qrOverlay.style.animation = 'qrFadeOut 0.3s ease';
        setTimeout(() => {
          qrOverlay.style.display = 'none';
          qrOverlay.style.animation = '';
        }, 300);
      }
    }

    // Voice concierge & assistant overlay
    if (data.voice) {
      updateVoiceOverlay(data.voice);
    }

    // Live Camera Clothing & AI Stylist card + pill
    const stylistPillEl = document.getElementById('stylist-live-pill');
    const liveClothingCardEl = document.getElementById('live-clothing-card');
    const liveClothingTextEl = document.getElementById('live-clothing-text');
    const invalidClothingTerms = ['uncertain', 'unclear', 'not detected', 'neutral top', 'topwear'];
    const detectedName = (data.stylist && data.stylist.detected && data.stylist.detected.name) || '';
    const isClothingInvalid = !detectedName || invalidClothingTerms.some(term => detectedName.toLowerCase().includes(term));

    if (!isClothingInvalid) {
      let outfitLabel = detectedName;
      if (stylistPillEl) {
        stylistPillEl.style.display = 'inline-block';
        stylistPillEl.textContent = `👁️ Wearing: ${outfitLabel}`;
      }
      if (liveClothingCardEl) {
        liveClothingCardEl.style.display = 'none';
      }
    } else {
      if (stylistPillEl) stylistPillEl.style.display = 'none';
      if (liveClothingCardEl) liveClothingCardEl.style.display = 'none';
    }

    // Live Camera Grooming & Wellness pill
    const groomingPillEl = document.getElementById('grooming-pill');
    if (groomingPillEl) {
      if (data.grooming && data.grooming.status === 'ok') {
        const g = data.grooming;
        const parts = [];
        if (g.well_groomed) parts.push('✨ Well-Groomed');
        if (g.facial_hair && g.facial_hair !== 'Clean shaven') parts.push(g.facial_hair);
        if (g.skin && g.skin.includes('Clear')) parts.push('Clear Skin');
        if (g.accessories && g.accessories.includes('Glasses')) parts.push('👓');

        const label = parts.length ? parts.slice(0, 2).join(' · ') : (g.facial_hair || 'Looking Fresh');
        groomingPillEl.style.display = 'inline-block';
        groomingPillEl.textContent = label;
      } else {
        groomingPillEl.style.display = 'none';
      }
    }

    // ESP32 telemetry: live room temperature, humidity, light, motion
    const indoorClimateEl = document.getElementById('indoor-climate');
    const indoorTempEl = document.getElementById('indoor-temp');
    const indoorHumEl = document.getElementById('indoor-hum');
    const sensorReadingsEl = document.getElementById('sensor-readings');
    const sensorTempHumEl = document.getElementById('sensor-temp-hum');
    const sensorLightMotionEl = document.getElementById('sensor-light-motion');

    if (sensorReadingsEl) {
      sensorReadingsEl.style.display = 'flex';
    }

    const sensors = data.sensors || {};
    const hasTemp = sensors.temperature !== null && sensors.temperature !== undefined;
    const hasHum = sensors.humidity !== null && sensors.humidity !== undefined;

    if (hasTemp) {
      const tempVal = Number(sensors.temperature).toFixed(1);
      const humVal = hasHum ? Math.round(Number(sensors.humidity)) : null;

      if (indoorClimateEl && indoorTempEl) {
        indoorClimateEl.style.display = 'flex';
        indoorTempEl.textContent = `${tempVal}°C`;
        if (indoorHumEl && humVal !== null) {
          indoorHumEl.textContent = `${humVal}% Hum`;
        }
      }

      if (sensorTempHumEl) {
        sensorTempHumEl.textContent = humVal !== null ? `${tempVal}°C · ${humVal}% Hum` : `${tempVal}°C`;
      }

      if (esp32StatusEl) {
        esp32StatusEl.textContent = `ESP32: ${data.system ? data.system.esp32_status : 'Online'} (${tempVal}°C)`;
      }
    } else {
      if (indoorClimateEl) indoorClimateEl.style.display = 'none';
      if (sensorTempHumEl) {
        sensorTempHumEl.textContent = 'Active (Ready)';
      }
      if (esp32StatusEl) {
        const s = (data.system && data.system.esp32_status) ? data.system.esp32_status : 'Online';
        esp32StatusEl.textContent = s.startsWith('ESP32') ? s : `ESP32: ${s}`;
      }
    }

    if (sensorLightMotionEl) {
      const lightStr = sensors.light ? sensors.light.toUpperCase() : 'NORMAL';
      const motionStr = sensors.motion ? 'MOTION' : 'STILL';
      sensorLightMotionEl.textContent = `${lightStr} · ${motionStr}`;
    }

    if (esp32DotEl) {
      const isOnline = data.system && data.system.esp32_status === 'online';
      esp32DotEl.className = 'status-dot ' + (
        isOnline ? 'connected' : (data.system && data.system.esp32_mock_mode ? 'mock' : '')
      );
    }

    const camStatus = ((data.system && data.system.camera_status) || '').toLowerCase();
    if (cameraStatusEl) {
      cameraStatusEl.textContent = `Camera: ${data.system ? data.system.camera_status : '—'}`;
    }
    if (cameraDotEl) {
      let camDotClass = '';
      if (camStatus.includes('recognized') || camStatus === 'online') {
        camDotClass = 'connected';
      } else if (camStatus.includes('scanning')) {
        camDotClass = 'scanning';
      } else if (camStatus.includes('standby')) {
        camDotClass = 'standby';
      } else if (data.system && data.system.camera_mock_mode) {
        camDotClass = 'mock';
      }
      cameraDotEl.className = 'status-dot ' + camDotClass;
    }
  } catch (err) {
    if (esp32StatusEl) esp32StatusEl.textContent = 'ESP32: unavailable';
    if (cameraStatusEl) cameraStatusEl.textContent = 'Camera: unavailable';
  }
}

async function updateOutfit(userId) {
  const outfitItemsEl = document.getElementById('outfit-items');
  const stylistPillEl = document.getElementById('stylist-live-pill');
  if (!outfitItemsEl) return;

  try {
    const targetUser = userId || currentUserId || '';
    const url = targetUser ? `/api/outfit?user_id=${encodeURIComponent(targetUser)}` : '/api/outfit';
    const res = await fetch(url);
    const data = await res.json();

    if (data.status === 'empty_wardrobe') {
      currentRecommendationItems = [];
      const feedbackControls = document.getElementById('outfit-feedback-controls');
      if (feedbackControls) feedbackControls.style.display = 'none';
      const adviceEl = document.getElementById('outfit-styling-advice');
      if (adviceEl) adviceEl.style.display = 'none';
      outfitItemsEl.innerHTML = `
        <div class="outfit-empty">
          Wardrobe empty for ${escapeHtml(targetUser || 'user')}.<br>
          <div style="margin-top: 8px; display: flex; gap: 8px; flex-wrap: wrap;">
            <button onclick="seedStarterWardrobeFromMirror()" style="cursor:pointer; background: rgba(192,132,252,0.15); border: 1px solid rgba(192,132,252,0.4); color: #c084fc; border-radius: 8px; padding: 4px 10px; font-size: 0.75rem;">+ Load Starter Wardrobe</button>
            <a href="/wardrobe" style="color: #38bdf8; font-size: 0.75rem; text-decoration: none; padding: 4px 10px; border: 1px solid rgba(56,189,248,0.3); border-radius: 8px;">Upload Clothes on Phone</a>
          </div>
        </div>`;
      refreshStyleEvolution(targetUser);
      return;
    }

    if (!data.items || data.items.length === 0) {
      currentRecommendationItems = [];
      outfitItemsEl.innerHTML = '<div class="outfit-empty">No suitable outfit found.</div>';
      return;
    }

    const headerLabelEl = document.querySelector('.outfit-header .region-label');
    if (headerLabelEl && data.occasion) {
      headerLabelEl.textContent = `Today's Outfit · ${data.occasion}`;
    }

    let cardsHtml = data.items.map(item => {
      const imgSrc = item.image_url || (item.image ? `/wardrobe-images/${item.user_id}/${item.image}` : `/wardrobe-images/placeholder?category=${encodeURIComponent(item.category || 'top')}&color=${encodeURIComponent(item.color || '')}&name=${encodeURIComponent(item.name || '')}`);
      const imgHtml = `<img src="${imgSrc}" class="outfit-card-img" alt="${escapeHtml(item.name)}" onerror="this.onerror=null; this.src='/wardrobe-images/placeholder?category=${encodeURIComponent(item.category || 'top')}';" />`;
      
      return `
        <div class="outfit-card" title="From your wardrobe">
          ${imgHtml}
          <div class="outfit-card-info">
            <div class="outfit-card-label">${item.label}</div>
            <div class="outfit-card-name">${escapeHtml(item.name)}</div>
          </div>
        </div>
      `;
    }).join('');

    if (data.out_of_wardrobe && data.out_of_wardrobe.length > 0) {
      cardsHtml += data.out_of_wardrobe.slice(0, 2).map(item => {
        const oowSrc = item.image_url || (item.image ? `/wardrobe-images/catalog/${item.image}` : `/wardrobe-images/placeholder?category=${encodeURIComponent(item.category || 'top')}`);
        return `
        <div class="outfit-card outfit-card-oow" title="${escapeHtml(item.reason || '')}">
          <img src="${oowSrc}" class="outfit-card-img" alt="${escapeHtml(item.name)}" style="opacity: 0.85; filter: grayscale(0.2);" onerror="this.onerror=null; this.src='/wardrobe-images/placeholder?category=${encodeURIComponent(item.category || 'top')}';" />
          <div class="outfit-card-info">
            <div class="outfit-card-label" style="color: #cbd5e1;">+ Suggested</div>
            <div class="outfit-card-name" style="opacity: 0.9;">${escapeHtml(item.name)}</div>
          </div>
        </div>
      `;
      }).join('');
    }

    outfitItemsEl.innerHTML = cardsHtml;
    const adviceEl = document.getElementById('outfit-styling-advice');
    if (adviceEl) {
      if (data.styling_advice) {
        adviceEl.style.display = 'block';
        adviceEl.textContent = data.styling_advice;
      } else {
        adviceEl.style.display = 'none';
      }
    }
    currentRecommendationItems = data.items.filter(item => Number.isInteger(Number(item.id)));
    const feedbackControls = document.getElementById('outfit-feedback-controls');
    if (feedbackControls) {
      feedbackControls.style.display = 'none';
      feedbackControls.innerHTML = '';
    }
    refreshStyleEvolution(targetUser);

    // Fetch live camera clothing detection for stylist pill
    try {
      const sUrl = targetUser ? `/api/mirror/clothing/status?user_id=${encodeURIComponent(targetUser)}` : '/api/mirror/clothing/status';
      const sRes = await fetch(sUrl);
      const sData = await sRes.json();
      const invalidTerms = ['uncertain', 'unclear', 'not detected', 'neutral top', 'topwear'];
      const sName = (sData && sData.detected && sData.detected.name) || '';
      const isInvalid = !sName || invalidTerms.some(term => sName.toLowerCase().includes(term));
      if (!isInvalid && stylistPillEl) {
        stylistPillEl.style.display = 'inline-block';
        stylistPillEl.textContent = `👁️ Wearing: ${sName}`;
      } else if (stylistPillEl) {
        stylistPillEl.style.display = 'none';
      }
    } catch (sErr) {
      // Ignore background camera status fetch error
    }
  } catch (err) {
    outfitItemsEl.innerHTML = '<div class="outfit-empty">Outfit engine offline</div>';
  }
}

async function saveOutfitMemory(eventType) {
  if (!currentRecommendationItems.length) return;
  const worn = eventType === 'worn';
  const response = await fetch(worn ? '/api/outfit/worn' : '/api/outfit/feedback', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      user_id: currentUserId || '',
      item_ids: currentRecommendationItems.map(item => item.id),
      feedback: eventType
    })
  });
  const data = await response.json();
  const evolution = document.getElementById('style-evolution');
  if (evolution) evolution.textContent = data.message || (data.status === 'ok' ? 'Style memory updated.' : data.message || 'Could not save outfit feedback.');
  if (data.status === 'ok') refreshStyleEvolution(currentUserId);
}

async function refreshStyleEvolution(userId) {
  const evolution = document.getElementById('style-evolution');
  if (!evolution) return;
  try {
    const query = userId ? `?user_id=${encodeURIComponent(userId)}` : '';
    const response = await fetch(`/api/style/evolution${query}`);
    const data = await response.json();
    evolution.textContent = data.summary || '';
  } catch (err) {
    evolution.textContent = 'Style timeline unavailable.';
  }
}

async function startGetReadyMode() {
  const button = document.getElementById('get-ready-btn');
  if (button) button.disabled = true;
  try {
    const response = await fetch('/api/voice/briefing/play', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: currentUserId || '', target: 'mirror' })
    });
    const data = await response.json();
    if (data.status !== 'ok') throw new Error(data.message || 'Briefing unavailable');
    if (button) button.textContent = '✨ Briefing started';
  } catch (err) {
    if (button) button.textContent = 'Briefing unavailable';
  } finally {
    setTimeout(() => {
      if (button) {
        button.textContent = '✨ Get me ready';
        button.disabled = false;
      }
    }, 3500);
  }
}

function applyGesture(action, sequence) {
  if (!sequence || sequence === lastGestureSequence) return;
  lastGestureSequence = sequence;
  if (action === 'switch_view') {
    const nextFocus = document.body.dataset.mirrorFocus === 'schedule' ? 'outfit' : 'schedule';
    document.body.dataset.mirrorFocus = nextFocus;
    return;
  }
  if (action === 'dismiss') {
    const overlay = document.getElementById('voice-overlay');
    if (overlay) overlay.style.display = 'none';
  }
}

// Initial load
updateClock();
updateGreeting();
updateStatus();
updateWeather();
updateCalendar();
updateOutfit();
pollVoiceFast();
startCameraFeed();

// Timers
setInterval(updateClock, 1000 * 30);
setInterval(updateGreeting, 1000 * 60 * 15);
setInterval(updateStatus, 1200);           // Poll active user and status every 1.2s for instantaneous face recognition updates
setInterval(updateCalendar, 1000 * 30);     // Periodic calendar refresh
setInterval(updateOutfit, 1000 * 60 * 30);  // Outfit refresh every 30 mins
setInterval(updateWeather, 1000 * 60 * 10); // Weather refresh every 10 mins

// Voice Assistant Interactive Modal
function openVoiceModal() {
  const modal = document.getElementById('voice-ask-modal');
  if (modal) {
    modal.style.display = 'flex';
    refreshVoiceHistory();
    const input = document.getElementById('voice-ask-input');
    if (input) setTimeout(() => input.focus(), 50);
  }
}

async function refreshVoiceHistory() {
  const historyEl = document.getElementById('voice-history');
  const enabledEl = document.getElementById('voice-history-enabled');
  if (!historyEl) return;
  try {
    const [historyRes, preferencesRes] = await Promise.all([
      fetch('/api/voice/history'),
      fetch('/api/voice/preferences')
    ]);
    const data = await historyRes.json();
    const preferences = await preferencesRes.json();
    if (enabledEl) enabledEl.checked = data.enabled;
    const modeEl = document.getElementById('voice-language-mode');
    if (modeEl) modeEl.value = preferences.language_mode || 'english';
    historyEl.innerHTML = data.history.length
      ? data.history.map(item => `<div style="border-top:1px solid #333;padding:7px 0;"><div><strong>You:</strong> ${escapeHtml(item.query || '')}</div><div><strong>AAINA:</strong> ${escapeHtml(item.reply || '')}${item.feedback === 'reported_wrong' ? ' <span style="color:#fca5a5">· Reported</span>' : ''}</div></div>`).join('')
      : `<div style="color:#94a3b8;padding:6px 0;">${data.enabled ? 'No saved conversations yet.' : 'Conversation history is paused.'}</div>`;
  } catch (err) {
    historyEl.textContent = 'Conversation history unavailable.';
  }
}

async function saveVoiceLanguageMode(languageMode) {
  await fetch('/api/voice/preferences', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ language_mode: languageMode })
  });
}

async function setVoiceHistoryEnabled(enabled) {
  await fetch('/api/voice/history', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'set_enabled', enabled })
  });
  refreshVoiceHistory();
}

async function reportLatestVoiceReply() {
  const response = await fetch('/api/voice/history', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'report' })
  });
  const data = await response.json();
  const responseEl = document.getElementById('voice-modal-response');
  if (responseEl) {
    responseEl.style.display = 'block';
    responseEl.textContent = data.status === 'ok' ? 'Flagged the latest answer for review.' : (data.message || 'Could not report an answer.');
  }
  refreshVoiceHistory();
}

async function clearVoiceHistory() {
  if (!window.confirm('Erase all saved voice conversation history?')) return;
  await fetch('/api/voice/history', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'clear' })
  });
  refreshVoiceHistory();
}

function closeVoiceModal() {
  const modal = document.getElementById('voice-ask-modal');
  if (modal) modal.style.display = 'none';
}

function quickAsk(text) {
  const input = document.getElementById('voice-ask-input');
  if (input) {
    input.value = text;
    submitVoiceQuery();
  }
}

async function submitVoiceQuery() {
  const input = document.getElementById('voice-ask-input');
  const submitBtn = document.getElementById('voice-ask-submit');
  const respEl = document.getElementById('voice-modal-response');
  if (!input || !input.value.trim()) return;

  const query = input.value.trim();
  if (submitBtn) submitBtn.disabled = true;
  if (respEl) {
    respEl.style.display = 'block';
    respEl.innerHTML = '<span style="color: #94a3b8;">ReflectAI is thinking...</span>';
  }

  try {
    const res = await fetch('/api/voice/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: query, user_id: currentUserId || '', speak_mirror: true }),
    });
    const data = await res.json();
    if (respEl) {
      if (data.status === 'ok') {
        respEl.innerHTML = `<strong>Assistant:</strong> ${escapeHtml(data.reply || 'No reply generated.')}`;
        setTimeout(updateStatus, 300);
        refreshVoiceHistory();
        if (data.action && (data.action.includes('reminder') || data.action.includes('user') || data.action.includes('privacy'))) {
          setTimeout(() => {
            updateCalendar(currentUserId);
            updateOutfit(currentUserId);
          }, 600);
        }
      } else {
        respEl.innerHTML = `<span style="color: #ef4444;">Error: ${escapeHtml(data.message || 'Failed to process query')}</span>`;
      }
    }
  } catch (err) {
    if (respEl) {
      respEl.innerHTML = `<span style="color: #ef4444;">Network error connecting to Voice Assistant</span>`;
    }
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

// Press 'v' to toggle voice modal, 's' to toggle schedule modal
document.addEventListener('keydown', (e) => {
  const activeTag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
  if (activeTag === 'input' || activeTag === 'textarea') {
    if (e.key === 'Escape') {
      closeVoiceModal();
      closeScheduleModal();
    }
    return;
  }

  if (e.key === 'v' || e.key === 'V') {
    e.preventDefault();
    openVoiceModal();
  } else if (e.key === 's' || e.key === 'S') {
    e.preventDefault();
    openScheduleModal();
  } else if (e.key === 'Escape') {
    closeVoiceModal();
    closeScheduleModal();
  }
});

// Schedule Interactive Modal
function openScheduleModal() {
  const modal = document.getElementById('schedule-add-modal');
  if (modal) {
    modal.style.display = 'flex';
    const input = document.getElementById('schedule-title-input');
    if (input) setTimeout(() => input.focus(), 50);
  }
}

function closeScheduleModal() {
  const modal = document.getElementById('schedule-add-modal');
  if (modal) modal.style.display = 'none';
  const respEl = document.getElementById('schedule-modal-response');
  if (respEl) respEl.style.display = 'none';
}

function quickSchedule(title, time) {
  const titleInput = document.getElementById('schedule-title-input');
  const timeInput = document.getElementById('schedule-time-input');
  if (titleInput) titleInput.value = title;
  if (timeInput) timeInput.value = time;
  submitScheduleEvent();
}

async function submitScheduleEvent() {
  const titleInput = document.getElementById('schedule-title-input');
  const timeInput = document.getElementById('schedule-time-input');
  const submitBtn = document.getElementById('schedule-submit-btn');
  const respEl = document.getElementById('schedule-modal-response');

  if (!titleInput || !titleInput.value.trim()) return;
  const title = titleInput.value.trim();
  const timeStr = timeInput ? timeInput.value.trim() : 'Today';

  if (submitBtn) submitBtn.disabled = true;
  if (respEl) {
    respEl.style.display = 'block';
    respEl.innerHTML = '<span style="color: #94a3b8;">Adding to schedule...</span>';
  }

  try {
    const res = await fetch('/api/calendar', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: currentUserId || 'guest',
        title: title,
        time: timeStr || 'Today',
        date: selectedCalendarDate ? selectedCalendarDate.toISOString().split('T')[0] : (new Date()).toISOString().split('T')[0]
      })
    });
    const data = await res.json();
    if (data.status === 'ok') {
      if (respEl) {
        respEl.innerHTML = `<span style="color: #10b981;">✓ ${escapeHtml(data.message)}</span>`;
      }
      titleInput.value = '';
      if (timeInput) timeInput.value = '';
      updateCalendar(currentUserId);
      setTimeout(closeScheduleModal, 1200);
    } else {
      if (respEl) {
        respEl.innerHTML = `<span style="color: #ef4444;">Error: ${escapeHtml(data.error || 'Failed to add event')}</span>`;
      }
    }
  } catch (err) {
    if (respEl) {
      respEl.innerHTML = `<span style="color: #ef4444;">Network error adding schedule event</span>`;
    }
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

// ── Manual QR Modal Controls ────────────────────────────────
let manualQrTimer = null;

function openQrModal() {
  const qrOverlay = document.getElementById('qr-register-overlay');
  const qrContainer = document.getElementById('qr-code-container');
  const qrCountdown = document.getElementById('qr-countdown');
  if (!qrOverlay || !qrContainer) return;

  const appUrl = `${window.location.protocol}//${window.location.host}/app`;
  qrContainer.innerHTML = '';
  if (typeof QRCode !== 'undefined') {
    new QRCode(qrContainer, {
      text: appUrl,
      width: 200,
      height: 200,
      colorDark: '#000000',
      colorLight: '#ffffff',
      correctLevel: QRCode.CorrectLevel.M
    });
  } else {
    qrContainer.innerHTML = `<a href="/app" style="color:#38bdf8; font-size:1rem; word-break:break-all;">${appUrl}</a>`;
  }

  qrOverlay.style.display = 'flex';
  qrOverlay.style.animation = 'qrFadeIn 0.3s ease';

  let remaining = 30;
  if (qrCountdown) qrCountdown.textContent = remaining;
  if (manualQrTimer) clearInterval(manualQrTimer);

  manualQrTimer = setInterval(() => {
    remaining -= 1;
    if (qrCountdown) qrCountdown.textContent = remaining;
    if (remaining <= 0) {
      closeQrModal();
    }
  }, 1000);
}

function closeQrModal() {
  const qrOverlay = document.getElementById('qr-register-overlay');
  if (manualQrTimer) {
    clearInterval(manualQrTimer);
    manualQrTimer = null;
  }
  if (qrOverlay) {
    qrOverlay.style.animation = 'qrFadeOut 0.2s ease';
    setTimeout(() => {
      qrOverlay.style.display = 'none';
      qrOverlay.style.animation = '';
    }, 200);
  }
}

// Keyboard shortcuts: 'Q' opens QR registration, 'S' opens schedule, 'V' opens voice, 'W' opens wardrobe
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'q' || e.key === 'Q') {
    const qrOverlay = document.getElementById('qr-register-overlay');
    if (qrOverlay && qrOverlay.style.display === 'flex') {
      closeQrModal();
    } else {
      openQrModal();
    }
  } else if (e.key === 'w' || e.key === 'W') {
    const wModal = document.getElementById('wardrobe-view-modal');
    if (wModal && wModal.style.display === 'flex') {
      closeWardrobeModal();
    } else {
      openWardrobeModal();
    }
  }
});

// ── Smart Wardrobe Gallery Modal ──────────────────────────────
let currentWardrobeItems = [];
let currentWardrobeFilter = 'all';

async function openWardrobeModal() {
  const modal = document.getElementById('wardrobe-view-modal');
  if (!modal) return;
  modal.style.display = 'flex';
  const title = document.getElementById('wardrobe-modal-title');
  if (title) title.textContent = `${(currentUserId || 'My').toUpperCase()}'s Wardrobe`;
  await loadWardrobeItems();
}

function closeWardrobeModal() {
  const modal = document.getElementById('wardrobe-view-modal');
  if (modal) modal.style.display = 'none';
}

async function loadWardrobeItems() {
  const grid = document.getElementById('wardrobe-items-grid');
  const badge = document.getElementById('wardrobe-count-badge');
  if (!grid) return;
  grid.innerHTML = '<div style="color: #94a3b8; font-size: 0.85rem; padding: 20px 0; text-align: center; grid-column: 1 / -1;">Loading clothes...</div>';

  try {
    const user = currentUserId || 'guest';
    const res = await fetch(`/api/wardrobe?user_id=${encodeURIComponent(user)}`);
    const data = await res.json();
    currentWardrobeItems = data.items || [];
    if (badge) badge.textContent = `${currentWardrobeItems.length} items`;
    renderWardrobeGrid();
  } catch (e) {
    grid.innerHTML = '<div style="color: #ef4444; font-size: 0.85rem; padding: 20px 0; text-align: center; grid-column: 1 / -1;">Failed to load wardrobe</div>';
  }
}

function filterWardrobeCategory(cat, btn) {
  currentWardrobeFilter = cat;
  const tabs = document.querySelectorAll('#wardrobe-view-modal .voice-chip');
  tabs.forEach(t => {
    t.style.background = 'rgba(255, 255, 255, 0.06)';
    t.style.borderColor = 'rgba(255, 255, 255, 0.12)';
    t.style.color = '#cbd5e1';
  });
  if (btn) {
    btn.style.background = 'rgba(192, 132, 252, 0.2)';
    btn.style.borderColor = '#c084fc';
    btn.style.color = '#fff';
  }
  renderWardrobeGrid();
}

function renderWardrobeGrid() {
  const grid = document.getElementById('wardrobe-items-grid');
  if (!grid) return;

  const items = currentWardrobeFilter === 'all'
    ? currentWardrobeItems
    : currentWardrobeItems.filter(i => (i.category || '').toLowerCase() === currentWardrobeFilter);

  if (!items.length) {
    grid.innerHTML = `
      <div style="color: #94a3b8; font-size: 0.85rem; padding: 24px 0; text-align: center; grid-column: 1 / -1;">
        No ${currentWardrobeFilter !== 'all' ? currentWardrobeFilter : ''} clothes in closet.<br>
        <button onclick="seedStarterWardrobeFromMirror()" style="margin-top: 10px; cursor: pointer; background: rgba(192,132,252,0.15); border: 1px solid rgba(192,132,252,0.4); color: #c084fc; border-radius: 8px; padding: 4px 12px; font-size: 0.78rem;">+ Load Starter Essentials</button>
      </div>`;
    return;
  }

  grid.innerHTML = items.map(item => {
    const cat = (item.category || 'top').toLowerCase();
    const imgSrc = item.image_url || (item.image_filename ? `/wardrobe-images/${item.user_id}/${item.image_filename}` : `/wardrobe-images/placeholder?category=${encodeURIComponent(cat)}&color=${encodeURIComponent(item.color || '')}&name=${encodeURIComponent(item.name || '')}`);
    const iconHtml = `<img src="${imgSrc}" class="wardrobe-item-img" alt="${escapeHtml(item.name)}" onerror="this.onerror=null; this.src='/wardrobe-images/placeholder?category=${encodeURIComponent(cat)}';" />`;
    const colorTag = item.color ? `<span style="display:inline-block; font-size:0.65rem; color:#cbd5e1;">${escapeHtml(item.color)}</span>` : '';

    return `
      <div class="wardrobe-item-card">
        ${iconHtml}
        <div class="wardrobe-item-name">${escapeHtml(item.name)}</div>
        <div class="wardrobe-item-cat">${cat} ${colorTag ? '· ' + colorTag : ''}</div>
        <div class="wardrobe-item-meta">${item.times_worn ? 'Worn ' + item.times_worn + 'x' : 'Fresh'}</div>
      </div>
    `;
  }).join('');
}

async function refreshWardrobeModal() {
  await loadWardrobeItems();
}

async function seedStarterWardrobeFromMirror() {
  try {
    const user = currentUserId || 'guest';
    const res = await fetch('/api/wardrobe/seed', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: user }),
    });
    const data = await res.json();
    await loadWardrobeItems();
    updateOutfit(user);
  } catch (e) {
    console.error('Error seeding wardrobe:', e);
  }
}

// ---------- Voice Overlay & Sub-200ms Fast Polling ----------
function updateVoiceOverlay(voice) {
  if (!voice) return;
  const state = voice.state || 'idle';
  _currentVoiceState = state;

  const voiceOverlayEl = document.getElementById('voice-overlay');
  const voiceDotEl = document.getElementById('voice-dot');
  const voiceStateTextEl = document.getElementById('voice-state-text');
  const voiceTranscriptEl = document.getElementById('voice-transcript');
  const voiceReplyEl = document.getElementById('voice-reply');
  const soundwaveBarsEl = document.getElementById('soundwave-bars');

  if (!voiceOverlayEl) return;

  if (state !== 'idle') {
    voiceOverlayEl.style.display = 'block';
    if (voiceDotEl) voiceDotEl.className = 'voice-dot ' + state;
    if (soundwaveBarsEl) {
      if (state === 'speaking' || state === 'listening' || state === 'processing') {
        soundwaveBarsEl.classList.add('active');
      } else {
        soundwaveBarsEl.classList.remove('active');
      }
    }
    if (voiceStateTextEl) {
      if (state === 'listening') {
        voiceStateTextEl.textContent = 'Listening... Speak your command';
      } else if (state === 'processing') {
        voiceStateTextEl.textContent = 'Thinking... Processing';
      } else if (state === 'speaking') {
        voiceStateTextEl.textContent = 'AAINA Speaking...';
      } else {
        voiceStateTextEl.textContent = state.charAt(0).toUpperCase() + state.slice(1) + '...';
      }
    }
    if (voiceTranscriptEl) {
      if (voice.text && voice.text !== 'Voice Concierge Briefing') {
        voiceTranscriptEl.style.display = 'block';
        voiceTranscriptEl.textContent = `"${voice.text}"`;
      } else {
        voiceTranscriptEl.style.display = 'none';
      }
    }
    if (voiceReplyEl) {
      voiceReplyEl.textContent = voice.reply || '';
    }
  } else {
    voiceOverlayEl.style.display = 'none';
    if (soundwaveBarsEl) soundwaveBarsEl.classList.remove('active');
  }
}

async function pollVoiceFast() {
  try {
    const res = await fetch('/api/voice/state');
    if (res.ok) {
      const data = await res.json();
      if (data && data.voice) {
        updateVoiceOverlay(data.voice);
      }
    }
  } catch (err) {
    // Silent failover
  } finally {
    // Adaptive polling: 150ms when listening/processing/speaking, 280ms when idle
    const delay = (_currentVoiceState !== 'idle') ? 150 : 280;
    _voicePollTimer = setTimeout(pollVoiceFast, delay);
  }
}

// ---------- Live Camera Preview Controls & Robust Frame Streamer ----------
function toggleCameraPreview(e) {
  if (e) e.stopPropagation();
  const body = document.getElementById('camera-preview-body');
  const btn = document.getElementById('camera-preview-toggle');
  if (!body || !btn) return;

  if (body.style.display === 'none') {
    body.style.display = 'flex';
    btn.textContent = '−';
    btn.title = 'Minimize Preview';
    _cameraFeedActive = true;
    if (!_cameraFeedRunning) startCameraFeed();
  } else {
    body.style.display = 'none';
    btn.textContent = '+';
    btn.title = 'Expand Preview';
    _cameraFeedActive = false;
  }
}

function handleCameraPreviewError(img) {
  // Handled smoothly by startCameraFeed auto-retry loop
}

function startCameraFeed() {
  const canvas = document.getElementById('camera-preview-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  _cameraFeedRunning = true;

  function loadNextFrame() {
    if (!_cameraFeedActive) {
      _cameraFeedRunning = false;
      return;
    }

    const body = document.getElementById('camera-preview-body');
    if (body && body.style.display === 'none') {
      setTimeout(loadNextFrame, 600);
      return;
    }

    const img = new Image();
    img.onload = () => {
      try {
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      } catch (err) {}
      setTimeout(loadNextFrame, 75); // ~13 FPS, zero socket exhaustion
    };
    img.onerror = () => {
      setTimeout(loadNextFrame, 500);
    };
    img.src = '/api/camera/frame?t=' + Date.now();
  }

  loadNextFrame();
}
