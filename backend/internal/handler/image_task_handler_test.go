package handler

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	middleware2 "github.com/Wei-Shaw/sub2api/internal/server/middleware"
	"github.com/Wei-Shaw/sub2api/internal/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type asyncImageMemoryStore struct {
	mu    sync.RWMutex
	tasks map[string]*service.ImageTaskRecord
}

func (s *asyncImageMemoryStore) Save(_ context.Context, task *service.ImageTaskRecord, _ time.Duration) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	copy := *task
	copy.Result = append(json.RawMessage(nil), task.Result...)
	copy.Error = append(json.RawMessage(nil), task.Error...)
	s.tasks[task.ID] = &copy
	return nil
}

func (s *asyncImageMemoryStore) Get(_ context.Context, id string) (*service.ImageTaskRecord, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	task := s.tasks[id]
	if task == nil {
		return nil, service.ErrImageTaskNotFound
	}
	copy := *task
	copy.Result = append(json.RawMessage(nil), task.Result...)
	copy.Error = append(json.RawMessage(nil), task.Error...)
	return &copy, nil
}

func TestAsyncImageHandlerSubmitAndPoll(t *testing.T) {
	gin.SetMode(gin.TestMode)
	store := &asyncImageMemoryStore{tasks: make(map[string]*service.ImageTaskRecord)}
	tasks := service.NewImageTaskServiceWithUploader(store, nil, time.Hour, time.Minute)
	release := make(chan struct{})
	executedPath := make(chan string, 1)
	h := &AsyncImageHandler{tasks: tasks}
	h.execute = func(_ string, c *gin.Context) {
		executedPath <- c.Request.URL.Path
		<-release
		c.JSON(http.StatusOK, gin.H{"created": 123, "data": []gin.H{{"url": "https://example.test/image.png"}}})
	}

	router := gin.New()
	router.Use(func(c *gin.Context) {
		groupID := int64(3)
		c.Set(string(middleware2.ContextKeyAPIKey), &service.APIKey{
			ID:      9,
			UserID:  7,
			GroupID: &groupID,
			Group:   &service.Group{ID: groupID, Platform: service.PlatformOpenAI, AllowImageGeneration: true},
		})
		c.Next()
	})
	router.POST("/v1/images/generations/async", h.Submit)
	router.GET("/v1/images/tasks/:task_id", h.Get)

	requestCtx, cancelRequest := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodPost, "/v1/images/generations/async", strings.NewReader(`{"model":"gpt-image-1","prompt":"cat"}`)).WithContext(requestCtx)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	router.ServeHTTP(w, req)
	require.Equal(t, http.StatusAccepted, w.Code)
	require.Equal(t, "no-store", w.Header().Get("Cache-Control"))
	require.Equal(t, "3", w.Header().Get("Retry-After"))

	var accepted struct {
		TaskID  string `json:"task_id"`
		Status  string `json:"status"`
		PollURL string `json:"poll_url"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &accepted))
	require.Equal(t, service.ImageTaskStatusProcessing, accepted.Status)
	require.Equal(t, "/v1/images/tasks/"+accepted.TaskID, accepted.PollURL)
	require.Equal(t, accepted.PollURL, w.Header().Get("Location"))
	select {
	case path := <-executedPath:
		require.Equal(t, "/v1/images/generations", path)
	case <-time.After(time.Second):
		t.Fatal("async generation did not execute")
	}

	// The detached background request must survive completion of/cancellation
	// from the short submission request.
	cancelRequest()
	close(release)
	require.Eventually(t, func() bool {
		got, err := tasks.Get(context.Background(), service.ImageTaskOwner{UserID: 7, APIKeyID: 9}, accepted.TaskID)
		return err == nil && got.Status == service.ImageTaskStatusCompleted
	}, time.Second, 10*time.Millisecond)

	pollReq := httptest.NewRequest(http.MethodGet, accepted.PollURL, nil)
	pollWriter := httptest.NewRecorder()
	router.ServeHTTP(pollWriter, pollReq)
	require.Equal(t, http.StatusOK, pollWriter.Code)
	require.Equal(t, "no-store", pollWriter.Header().Get("Cache-Control"))
	require.Empty(t, pollWriter.Header().Get("Retry-After"))
	require.Contains(t, pollWriter.Body.String(), "https://example.test/image.png")
}

func TestAsyncImageHandlerMultipartGenerationExecutesAsEdit(t *testing.T) {
	gin.SetMode(gin.TestMode)
	tests := []struct {
		name       string
		route      string
		imageField string
		wantPath   string
	}{
		{name: "standard", route: "/v1/images/generations/async", imageField: "image", wantPath: "/v1/images/edits"},
		{name: "array", route: "/v1/images/generations/async", imageField: "image[]", wantPath: "/v1/images/edits"},
		{name: "indexed", route: "/v1/images/generations/async", imageField: "image[0]", wantPath: "/v1/images/edits"},
		{name: "unversioned", route: "/images/generations/async", imageField: "image[]", wantPath: "/images/edits"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			store := &asyncImageMemoryStore{tasks: make(map[string]*service.ImageTaskRecord)}
			tasks := service.NewImageTaskServiceWithUploader(store, nil, time.Hour, time.Minute)
			gateway := &service.OpenAIGatewayService{}
			h := NewAsyncImageHandler(tasks, &OpenAIGatewayHandler{gatewayService: gateway})
			type observation struct {
				path            string
				inboundEndpoint string
				edits           bool
				err             error
				uploads         int
			}
			observed := make(chan observation, 1)
			h.execute = func(_ string, c *gin.Context) {
				body, readErr := io.ReadAll(c.Request.Body)
				if readErr != nil {
					observed <- observation{path: c.Request.URL.Path, err: readErr}
					c.JSON(http.StatusBadRequest, gin.H{"error": readErr.Error()})
					return
				}
				parsed, parseErr := gateway.ParseOpenAIImagesRequest(c, body)
				obs := observation{
					path:            c.Request.URL.Path,
					inboundEndpoint: GetInboundEndpoint(c),
					err:             parseErr,
				}
				if parsed != nil {
					obs.edits = parsed.IsEdits()
					obs.uploads = len(parsed.Uploads)
				}
				observed <- obs
				if parseErr != nil {
					c.JSON(http.StatusBadRequest, gin.H{"error": parseErr.Error()})
					return
				}
				c.JSON(http.StatusOK, gin.H{"created": 123, "data": []gin.H{{"url": "https://example.test/image.png"}}})
			}

			router := gin.New()
			router.Use(func(c *gin.Context) {
				groupID := int64(3)
				c.Set(ctxKeyInboundEndpoint, NormalizeInboundEndpoint(c.Request.URL.Path))
				c.Set(string(middleware2.ContextKeyAPIKey), &service.APIKey{
					ID: 9, UserID: 7, GroupID: &groupID,
					Group: &service.Group{ID: groupID, Platform: service.PlatformOpenAI, AllowImageGeneration: true},
				})
				c.Set(string(middleware2.ContextKeyUser), middleware2.AuthSubject{UserID: 7})
				c.Next()
			})
			router.POST(tt.route, h.Submit)

			var body bytes.Buffer
			writer := multipart.NewWriter(&body)
			require.NoError(t, writer.WriteField("model", "gpt-image-2"))
			require.NoError(t, writer.WriteField("prompt", "edit source"))
			imagePart, err := writer.CreateFormFile(tt.imageField, "source.png")
			require.NoError(t, err)
			_, err = imagePart.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0x00})
			require.NoError(t, err)
			require.NoError(t, writer.Close())

			req := httptest.NewRequest(http.MethodPost, tt.route, bytes.NewReader(body.Bytes()))
			req.Header.Set("Content-Type", writer.FormDataContentType())
			w := httptest.NewRecorder()
			router.ServeHTTP(w, req)
			require.Equal(t, http.StatusAccepted, w.Code, w.Body.String())

			select {
			case obs := <-observed:
				require.NoError(t, obs.err)
				require.Equal(t, tt.wantPath, obs.path)
				require.Equal(t, NormalizeInboundEndpoint(tt.wantPath), obs.inboundEndpoint)
				require.True(t, obs.edits)
				require.Equal(t, 1, obs.uploads)
			case <-time.After(time.Second):
				t.Fatal("async image edit did not execute")
			}
		})
	}
}

func TestAsyncOpenAIImageExecutionPath(t *testing.T) {
	generationPath := "/v1/images/generations"
	require.Equal(t, generationPath, asyncOpenAIImageExecutionPath(generationPath, &service.OpenAIImagesRequest{}))
	require.Equal(t, "/v1/images/edits", asyncOpenAIImageExecutionPath(generationPath, &service.OpenAIImagesRequest{
		Uploads: []service.OpenAIImagesUpload{{FieldName: "image[]", FileName: "source.png", Data: []byte("image")}},
	}))
	require.Equal(t, "/v1/images/edits", asyncOpenAIImageExecutionPath("/v1/images/edits", &service.OpenAIImagesRequest{
		Uploads: []service.OpenAIImagesUpload{{FieldName: "image", FileName: "source.png", Data: []byte("image")}},
	}))
}

// When object storage is not configured the feature is fully disabled: the
// endpoints must return 404 without creating a task or writing to Redis.
func TestAsyncImageHandlerDisabledReturns404(t *testing.T) {
	gin.SetMode(gin.TestMode)
	store := &asyncImageMemoryStore{tasks: make(map[string]*service.ImageTaskRecord)}
	tasks := service.NewImageTaskServiceWithOptions(store, time.Hour, time.Minute) // enabled == false
	h := &AsyncImageHandler{tasks: tasks}

	router := gin.New()
	router.Use(func(c *gin.Context) {
		groupID := int64(3)
		c.Set(string(middleware2.ContextKeyAPIKey), &service.APIKey{
			ID:      9,
			UserID:  7,
			GroupID: &groupID,
			Group:   &service.Group{ID: groupID, Platform: service.PlatformOpenAI, AllowImageGeneration: true},
		})
		c.Next()
	})
	router.POST("/v1/images/generations/async", h.Submit)
	router.GET("/v1/images/tasks/:task_id", h.Get)

	req := httptest.NewRequest(http.MethodPost, "/v1/images/generations/async", strings.NewReader(`{"model":"gpt-image-1","prompt":"cat"}`))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	router.ServeHTTP(w, req)
	require.Equal(t, http.StatusNotFound, w.Code)
	require.Contains(t, w.Body.String(), "not enabled")

	pollReq := httptest.NewRequest(http.MethodGet, "/v1/images/tasks/imgtask_missing", nil)
	pollWriter := httptest.NewRecorder()
	router.ServeHTTP(pollWriter, pollReq)
	require.Equal(t, http.StatusNotFound, pollWriter.Code)

	// No task was created / persisted.
	require.Empty(t, store.tasks)
}
