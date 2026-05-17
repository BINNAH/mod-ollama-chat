#include "mod-ollama-chat_api.h"
#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat_httpclient.h"
#include "mod-ollama-chat-utilities.h"
#include "Log.h"
#include <sstream>
#include <nlohmann/json.hpp>
#include <fmt/core.h>
#include <thread>
#include <mutex>
#include <queue>
#include <future>

std::string ExtractTextBetweenDoubleQuotes(const std::string& response)
{
    size_t first = response.find('"');
    size_t second = response.find('"', first + 1);
    if (first != std::string::npos && second != std::string::npos) {
        return response.substr(first + 1, second - first - 1);
    }
    return response;
}

// Function to perform the API call.
std::string QueryOllamaAPI(const std::string& prompt)
{
    // Initialize our custom HTTP client
    static OllamaHttpClient httpClient;
    
    if (!httpClient.IsAvailable())
    {
        LOG_ERROR("server.loading", "[OllamaChat] ERROR: HTTP client not available. Check if Ollama service is running and accessible.");
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[OllamaChat] Debug: HTTP client initialization failed.");
        }
        return "";
    }

    std::string url   = g_OllamaUrl;
    std::string model = g_OllamaModel;

    // Sanitize the prompt to ensure it's valid UTF-8 before creating JSON
    std::string sanitizedPrompt = SanitizeUTF8(prompt);

    // Build OpenAI-compatible /v1/chat/completions request.
    // Talks directly to llama.cpp's llama-server (bypassing Ollama).
    nlohmann::json messages = nlohmann::json::array();
    if (!g_OllamaSystemPrompt.empty())
    {
        messages.push_back({{"role", "system"}, {"content", SanitizeUTF8(g_OllamaSystemPrompt)}});
    }
    messages.push_back({{"role", "user"}, {"content", sanitizedPrompt}});

    nlohmann::json requestData = {
        {"model",    model},
        {"messages", messages},
        {"stream",   false}
    };

    if (g_OllamaNumPredict > 0)             requestData["max_tokens"]     = g_OllamaNumPredict;
    if (g_OllamaTemperature   != 0.8f)      requestData["temperature"]    = g_OllamaTemperature;
    if (g_OllamaTopP          != 0.95f)     requestData["top_p"]          = g_OllamaTopP;
    if (g_OllamaRepeatPenalty != 1.1f)      requestData["repeat_penalty"] = g_OllamaRepeatPenalty;  // llama.cpp extension
    if (!g_OllamaSeed.empty())
    {
        try { requestData["seed"] = std::stoi(g_OllamaSeed); }
        catch (const std::exception&) {
            if (g_DebugEnabled)
                LOG_INFO("server.loading", "[Ollama Chat] Invalid seed value: {}", g_OllamaSeed);
        }
    }

    if (!g_OllamaStop.empty())
    {
        std::vector<std::string> stopSeqs;
        std::stringstream ss(g_OllamaStop);
        std::string item;
        while (std::getline(ss, item, ','))
        {
            size_t start = item.find_first_not_of(" \t");
            size_t end   = item.find_last_not_of(" \t");
            if (start != std::string::npos && end != std::string::npos)
                stopSeqs.push_back(item.substr(start, end - start + 1));
        }
        if (!stopSeqs.empty()) requestData["stop"] = stopSeqs;
    }

    // Qwen3/OmniCoder/DeepSeek-R1 thinking control via llama.cpp's chat-template kwargs.
    // When ThinkMode is off we explicitly disable thinking so the visible content isn't empty.
    requestData["chat_template_kwargs"] = {{"enable_thinking", g_ThinkModeEnableForModule ? true : false}};
    if (g_ThinkModeEnableForModule && g_DebugEnabled)
        LOG_INFO("server.loading", "[Ollama Chat] LLM set to Think mode.");

    std::string requestDataStr = requestData.dump();

    // Make HTTP POST request using our custom client
    std::string responseBuffer = httpClient.Post(url, requestDataStr);

    if (responseBuffer.empty())
    {
        LOG_ERROR("server.loading", "[OllamaChat] ERROR: Failed to reach LLM API at {}. Check URL configuration and network connectivity.", url);
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[OllamaChat] Debug: Empty response buffer from HTTP client. Model: {}", model);
        }
        return "";
    }

    std::string botReply;
    try
    {
        nlohmann::json jsonResponse = nlohmann::json::parse(responseBuffer);

        if (jsonResponse.contains("error"))
        {
            std::string errMsg = jsonResponse["error"].is_string()
                ? jsonResponse["error"].get<std::string>()
                : jsonResponse["error"].dump();
            LOG_ERROR("server.loading", "[OllamaChat] API returned error: {}", errMsg);
            return "";
        }

        if (jsonResponse.contains("choices") && jsonResponse["choices"].is_array()
            && !jsonResponse["choices"].empty())
        {
            const auto& choice = jsonResponse["choices"][0];
            if (choice.contains("message") && choice["message"].contains("content")
                && choice["message"]["content"].is_string())
            {
                botReply = choice["message"]["content"].get<std::string>();
            }
        }
    }
    catch (const std::exception& e)
    {
        LOG_ERROR("server.loading", "[OllamaChat] ERROR: JSON parsing failed. Exception: {}", e.what());
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[OllamaChat] Debug: Response buffer content: {}", responseBuffer);
        }
        return "";
    }

    botReply = ExtractTextBetweenDoubleQuotes(botReply);

    // Check for unclosed think tags
    if (botReply.find("<think>") != std::string::npos || botReply.find("</think>") != std::string::npos)
    {
        LOG_ERROR("server.loading", "[OllamaChat] ERROR: Unclosed <think> tags detected in response. This usually means the model's output was truncated.");
        LOG_ERROR("server.loading", "[OllamaChat] SOLUTION: Set 'OllamaChat.ThinkModeEnableForModule = 1' in mod_ollama_chat.conf");
        LOG_ERROR("server.loading", "[OllamaChat] SOLUTION: Set 'OllamaChat.NumPredict = 0' (unlimited tokens) in mod_ollama_chat.conf");
        LOG_ERROR("server.loading", "[OllamaChat] SOLUTION: Set 'OllamaChat.NumCtx = 0' (model default context) in mod_ollama_chat.conf");
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[OllamaChat] Debug: Partial response with think tags: {}", botReply);
        }
        return "";
    }

    if (botReply.empty())
    {
        LOG_ERROR("server.loading", "[OllamaChat] ERROR: Empty response extracted from API. Model may not have generated any output.");
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[OllamaChat] Debug: Raw extracted response was empty.");
        }
        return "";
    }

    if(g_DebugEnabled)
    {
        LOG_INFO("server.loading", "[Ollama Chat] Parsed bot response: {}", botReply);

        if (g_ThinkModeEnableForModule)
        {
            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] Bot used think.");
            }
        }
    }

    return botReply;
}

// Helper function to check if a response is valid (not empty and not an error)
bool IsValidAPIResponse(const std::string& response)
{
    if (response.empty())
    {
        return false;
    }
    // Response is valid if it's not empty
    return true;
}

QueryManager g_queryManager;

// Interface function to submit a query.
std::future<std::string> SubmitQuery(const std::string& prompt)
{
    return g_queryManager.submitQuery(prompt);
}