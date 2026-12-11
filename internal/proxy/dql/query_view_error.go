package dql

import (
	"context"
	"slices"

	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/proxy/taskmodel"
	"github.com/milvus-io/milvus/internal/views/queryclient"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// QueryViewLoadError preserves the public load-state errors for all query consumers.
// A missing view can mean release or temporary handoff/recovery. Consult the
// current configuration only on failure; never turn a loaded collection's
// transient view error into a terminal not-loaded error.
func QueryViewLoadError(ctx context.Context, node taskmodel.TaskNode, collectionID int64, partitions []int64, queryErr error) error {
	// Recv errors bypass the client's return-time conversion. Retry decisions must
	// use the original error; only this terminal boundary maps it to public codes.
	queryErr = queryclient.ToMilvusError(queryErr)
	if !errors.IsAny(queryErr, merr.ErrQueryViewNotReady, merr.ErrServiceUnavailable) {
		return queryErr
	}
	info, err := node.MixCoord().GetQueryViewLoadInfo(ctx, &querypb.GetQueryViewLoadInfoRequest{CollectionID: collectionID})
	if err := merr.CheckRPCCall(info, err); err != nil {
		if errors.Is(err, merr.ErrCollectionNotFound) && collectionStillExists(node, collectionID) {
			// A newly created collection can become visible to RootCoord before
			// its QueryView is published. Keep the request retryable instead of
			// turning that handoff window into a terminal "collection not found".
			return merr.Wrap(merr.ErrQueryViewNotReady, "query view is not ready for existing collection %d", collectionID)
		}
		if errors.IsAny(err, merr.ErrCollectionNotLoaded, merr.ErrCollectionNotFound) {
			return err
		}
		return queryErr
	}
	for _, partitionID := range partitions {
		if !slices.Contains(info.GetPartitionIDs(), partitionID) {
			return merr.WrapErrPartitionNotLoaded(partitionID)
		}
	}
	return queryErr
}

// collectionStillExists separates a dropped collection from a QueryView that
// has not caught up with an existing collection yet. A failed lookup is not
// evidence of a drop, so the caller keeps the original view error and retries.
func collectionStillExists(node taskmodel.TaskNode, collectionID int64) bool {
	if node == nil || collectionID <= 0 {
		return false
	}
	cache := node.GetMetaCache()
	if cache == nil {
		return false
	}
	if lookup, ok := cache.(interface{ HasCollectionID(int64) bool }); ok {
		return lookup.HasCollectionID(collectionID)
	}
	return false
}
