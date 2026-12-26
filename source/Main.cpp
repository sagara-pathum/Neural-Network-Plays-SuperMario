#include <cstdio>
#include <iostream>

#include <SDL2/SDL.h>

#include "Emulation/Controller.hpp"
#include "SMB/SMBEngine.hpp"
#include "Util/SharedControls.h"
#include "Util/SharedFrameBuffer.h"
#include "Util/Video.hpp"

#include "Configuration.hpp"
#include "Constants.hpp"

uint8_t* romImage;
static SDL_Window* window;
static SDL_Renderer* renderer;
static SDL_Texture* texture;
static SDL_Texture* scanlineTexture;
static SMBEngine* smbEngine = nullptr;
static uint32_t renderBuffer[RENDER_WIDTH * RENDER_HEIGHT];
static SharedFrameBuffer sharedFb;
static bool sharedFbReady = false;
static SharedControls sharedCtrl;
static bool sharedCtrlReady = false;
static constexpr Uint32 REMOTE_INPUT_TIMEOUT_MS = 500;

/**
 * Load the Super Mario Bros. ROM image.
 */
static bool loadRomImage()
{
    FILE* file = fopen(Configuration::getRomFileName().c_str(), "r");
    if (file == NULL)
    {
        std::cout << "Failed to open the file \"" << Configuration::getRomFileName() << "\". Exiting.\n";
        return false;
    }

    // Find the size of the file
    fseek(file, 0L, SEEK_END);
    size_t fileSize = ftell(file);
    fseek(file, 0L, SEEK_SET);

    // Read the entire file into a buffer
    romImage = new uint8_t[fileSize];
    fread(romImage, sizeof(uint8_t), fileSize, file);
    fclose(file);

    return true;
}

/**
 * SDL Audio callback function.
 */
static void audioCallback(void* userdata, uint8_t* buffer, int len)
{
    if (smbEngine != nullptr)
    {
        smbEngine->audioCallback(buffer, len);
    }
}

/**
 * Initialize libraries for use.
 */
static bool initialize()
{
    // Load the configuration
    //
    Configuration::initialize(CONFIG_FILE_NAME);

    // Load the SMB ROM image
    if (!loadRomImage())
    {
        return false;
    }

    // Initialize SDL
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO) < 0)
    {
        std::cout << "SDL_Init() failed during initialize(): " << SDL_GetError() << std::endl;
        return false;
    }

    // Create the window
    window = SDL_CreateWindow(APP_TITLE,
                              SDL_WINDOWPOS_UNDEFINED,
                              SDL_WINDOWPOS_UNDEFINED,
                              RENDER_WIDTH * Configuration::getRenderScale(),
                              RENDER_HEIGHT * Configuration::getRenderScale(),
                              0);
    if (window == nullptr)
    {
        std::cout << "SDL_CreateWindow() failed during initialize(): " << SDL_GetError() << std::endl;
        return false;
    }

    // Setup the renderer and texture buffer
    renderer = SDL_CreateRenderer(window, -1, (Configuration::getVsyncEnabled() ? SDL_RENDERER_PRESENTVSYNC : 0) | SDL_RENDERER_ACCELERATED);
    if (renderer == nullptr)
    {
        std::cout << "SDL_CreateRenderer() failed during initialize(): " << SDL_GetError() << std::endl;
        return false;
    }

    if (SDL_RenderSetLogicalSize(renderer, RENDER_WIDTH, RENDER_HEIGHT) < 0)
    {
        std::cout << "SDL_RenderSetLogicalSize() failed during initialize(): " << SDL_GetError() << std::endl;
        return false;
    }

    texture = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_ARGB8888, SDL_TEXTUREACCESS_STREAMING, RENDER_WIDTH, RENDER_HEIGHT);
    if (texture == nullptr)
    {
        std::cout << "SDL_CreateTexture() failed during initialize(): " << SDL_GetError() << std::endl;
        return false;
    }

    if (Configuration::getScanlinesEnabled())
    {
        scanlineTexture = generateScanlineTexture(renderer);
    }

    // Set up custom palette, if configured
    //
    if (!Configuration::getPaletteFileName().empty())
    {
        const uint32_t* palette = loadPalette(Configuration::getPaletteFileName());
        if (palette)
        {
            paletteRGB = palette;
        }
    }

    if (Configuration::getAudioEnabled())
    {
        // Initialize audio
        SDL_AudioSpec desiredSpec;
        desiredSpec.freq = Configuration::getAudioFrequency();
        desiredSpec.format = AUDIO_S8;
        desiredSpec.channels = 1;
        desiredSpec.samples = 2048;
        desiredSpec.callback = audioCallback;
        desiredSpec.userdata = NULL;

        SDL_AudioSpec obtainedSpec;
        SDL_OpenAudio(&desiredSpec, &obtainedSpec);

        // Start playing audio
        SDL_PauseAudio(0);
    }

    // Initialize POSIX shared memory IPC for external framebuffer/control consumers.
    // Failure is non-fatal so the game remains playable in local-only mode.
    SfbStatus fbStatus = sfb_create(&sharedFb, nullptr);
    if (fbStatus != SFB_OK)
    {
        std::cerr << "Warning: sfb_create() failed (" << sfb_status_string(fbStatus)
                  << "). Continuing without shared framebuffer output.\n";
        sharedFbReady = false;
    }
    else
    {
        sharedFbReady = true;
    }

    ScStatus ctrlStatus = sc_create(&sharedCtrl, nullptr);
    if (ctrlStatus != SC_OK)
    {
        std::cerr << "Warning: sc_create() failed (" << sc_status_string(ctrlStatus)
                  << "). Continuing in local keyboard-only mode.\n";
        sharedCtrlReady = false;
    }
    else
    {
        sharedCtrlReady = true;
    }

    return true;
}

/**
 * Shutdown libraries for exit.
 */
static void shutdown()
{
    if (sharedFbReady)
    {
        sfb_close(&sharedFb);
        sharedFbReady = false;
    }

    if (sharedCtrlReady)
    {
        sc_close(&sharedCtrl);
        sharedCtrlReady = false;
    }

    SDL_CloseAudio();

    SDL_DestroyTexture(scanlineTexture);
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);

    SDL_Quit();
}

static void mainLoop()
{
    SMBEngine engine(romImage);
    smbEngine = &engine;
    engine.reset();

    bool running = true;
    int progStartTime = SDL_GetTicks();
    int frame = 0;

    ScButtonState remoteInput;
    sc_clear_state(&remoteInput);
    bool hasRemoteInput = false;
    Uint32 lastRemoteInputMs = 0;

    while (running)
    {
        SDL_Event event;
        while (SDL_PollEvent(&event))
        {
            switch (event.type)
            {
            case SDL_QUIT:
                running = false;
                break;
            case SDL_WINDOWEVENT:
                switch (event.window.event)
                {
                case SDL_WINDOWEVENT_CLOSE:
                    running = false;
                    break;
                }
                break;

            default:
                break;
            }
        }

        // Poll shared-memory controls without blocking; retain the last remote state
        // briefly between writes and clear it after REMOTE_INPUT_TIMEOUT_MS so a
        // disconnected Python process never leaves buttons stuck.
        Uint32 nowTicks = SDL_GetTicks();
        if (sharedCtrlReady && sc_try_read_state(&sharedCtrl, &remoteInput, nullptr) == SC_OK)
        {
            hasRemoteInput = true;
            lastRemoteInputMs = nowTicks;
        }
        else if (hasRemoteInput && (nowTicks - lastRemoteInputMs) >= REMOTE_INPUT_TIMEOUT_MS)
        {
            hasRemoteInput = false;
            sc_clear_state(&remoteInput);
        }

        const Uint8* keys = SDL_GetKeyboardState(NULL);
        Controller& controller1 = engine.getController1();
        controller1.setButtonState(BUTTON_A,      keys[SDL_SCANCODE_X]         || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_A)));
        controller1.setButtonState(BUTTON_B,      keys[SDL_SCANCODE_Z]         || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_B)));
        controller1.setButtonState(BUTTON_SELECT, keys[SDL_SCANCODE_BACKSPACE] || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_SELECT)));
        controller1.setButtonState(BUTTON_START,  keys[SDL_SCANCODE_RETURN]    || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_START)));
        controller1.setButtonState(BUTTON_UP,     keys[SDL_SCANCODE_UP]        || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_UP)));
        controller1.setButtonState(BUTTON_DOWN,   keys[SDL_SCANCODE_DOWN]      || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_DOWN)));
        controller1.setButtonState(BUTTON_LEFT,   keys[SDL_SCANCODE_LEFT]      || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_LEFT)));
        controller1.setButtonState(BUTTON_RIGHT,  keys[SDL_SCANCODE_RIGHT]     || (hasRemoteInput && sc_get_button(&remoteInput, BUTTON_RIGHT)));

        if (keys[SDL_SCANCODE_R])
        {
            // Reset
            engine.reset();
        }
        if (keys[SDL_SCANCODE_ESCAPE])
        {
            // quit
            running = false;
            break;
        }
        if (keys[SDL_SCANCODE_F])
        {
            SDL_SetWindowFullscreen(window, SDL_WINDOW_FULLSCREEN_DESKTOP);
        }

        engine.update();
        engine.render(renderBuffer);

        if (sharedFbReady)
        {
            sfb_try_write_argb_frame(&sharedFb, renderBuffer, nullptr);
        }

        SDL_UpdateTexture(texture, NULL, renderBuffer, sizeof(uint32_t) * RENDER_WIDTH);

        SDL_RenderClear(renderer);

        // Render the screen
        SDL_RenderSetLogicalSize(renderer, RENDER_WIDTH, RENDER_HEIGHT);
        SDL_RenderCopy(renderer, texture, NULL, NULL);

        // Render scanlines
        //
        if (Configuration::getScanlinesEnabled())
        {
            SDL_RenderSetLogicalSize(renderer, RENDER_WIDTH * 3, RENDER_HEIGHT * 3);
            SDL_RenderCopy(renderer, scanlineTexture, NULL, NULL);
        }

        SDL_RenderPresent(renderer);

        /**
         * Ensure that the framerate stays as close to the desired FPS as possible. If the frame was rendered faster, then delay. 
         * If the frame was slower, reset time so that the game doesn't try to "catch up", going super-speed.
         */
        int now = SDL_GetTicks();
        int delay = progStartTime + int(double(frame) * double(MS_PER_SEC) / double(Configuration::getFrameRate())) - now;
        if(delay > 0) 
        {
            SDL_Delay(delay);
        }
        else 
        {
            frame = 0;
            progStartTime = now;
        }
        frame++;
    }
}

int main(int argc, char** argv)
{
    if (!initialize())
    {
        std::cout << "Failed to initialize. Please check previous error messages for more information. The program will now exit.\n";
        return -1;
    }

    mainLoop();

    shutdown();

    return 0;
}
