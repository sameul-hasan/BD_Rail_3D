import { Config } from '@remotion/cli/config';

// Set Google Chrome executable path
Config.setBrowserExecutable('/usr/bin/google-chrome');

// Configure Chromium flags for headless container execution
Config.setChromiumFlags({
  'no-sandbox': true,
  'disable-dev-shm-usage': true,
  'disable-gpu': true,
});

// Configure software OpenGL renderer fallback
Config.setChromiumOpenGlRenderer('swangle');

// Configure default video codec and pixel format
Config.setCodec('h264');
Config.setPixelFormat('yuv420p');
