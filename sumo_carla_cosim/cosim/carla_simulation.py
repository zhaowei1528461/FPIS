#!/usr/bin/env python

# Copyright (c) 2020 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
""" This module is responsible for the management of the carla simulation. """

# ==================================================================================================
# -- imports ---------------------------------------------------------------------------------------
# ==================================================================================================

import logging

import carla  # pylint: disable=import-error

from cosim.constants import INVALID_ACTOR_ID, SPAWN_OFFSET_Z
from cosim.map_loader import load_customized_world

# ==================================================================================================
# -- carla simulation ------------------------------------------------------------------------------
# ==================================================================================================


class CarlaSimulation(object):
    """
    CarlaSimulation is responsible for the management of the carla simulation.
    """
    def __init__(self, host, port, step_length, xdor_path, timeout=60.0):
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)

        self.world = load_customized_world(xdor_path, self.client)
        self.blueprint_library = self.world.get_blueprint_library()
        self.step_length = step_length

        # The following sets contain updated information for the current frame.
        self._active_actors = set()
        self.spawned_actors = set()
        self.destroyed_actors = set()
        self.last_spawn_error = None
        self._pending_cleanup_ids = set()

        # Set traffic lights.
        self._tls = {}  # {landmark_id: traffic_ligth_actor}

        tmp_map = self.world.get_map()
        for landmark in tmp_map.get_all_landmarks_of_type('1000001'):
            if landmark.id != '':
                traffic_ligth = self.world.get_traffic_light(landmark)
                if traffic_ligth is not None:
                    self._tls[landmark.id] = traffic_ligth
                else:
                    logging.warning('Landmark %s is not linked to any traffic light', landmark.id)

    def get_actor(self, actor_id):
        """
        Accessor for carla actor.
        """
        return self.world.get_actor(actor_id)

    # This is a workaround to fix synchronization issues when other carla clients remove an actor in
    # carla without waiting for tick (e.g., running sumo co-simulation and manual control at the
    # same time)
    def get_actor_light_state(self, actor_id):
        """
        Accessor for carla actor light state.

        If the actor is not alive, returns None.
        """
        try:
            actor = self.get_actor(actor_id)
            return actor.get_light_state()
        except RuntimeError:
            return None

    @property
    def traffic_light_ids(self):
        return set(self._tls.keys())

    @property
    def actor_ids(self):
        """Vehicle IDs from the most recently completed CARLA tick."""
        return set(self._active_actors)

    def get_traffic_light_state(self, landmark_id):
        """
        Accessor for traffic light state.

        If the traffic ligth does not exist, returns None.
        """
        if landmark_id not in self._tls:
            return None
        return self._tls[landmark_id].state

    def switch_off_traffic_lights(self):
        """
        Switch off all traffic lights.
        """
        for actor in self.world.get_actors():
            if actor.type_id == 'traffic.traffic_light':
                actor.freeze(True)
                # We set the traffic light to 'green' because 'off' state sets the traffic light to
                # 'red'.
                actor.set_state(carla.TrafficLightState.Green)

    def spawn_actor(self, blueprint, transform):
        """
        Spawns a new actor.

            :param blueprint: blueprint of the actor to be spawned.
            :param transform: transform where the actor will be spawned.
            :return: actor id if the actor is successfully spawned. Otherwise, INVALID_ACTOR_ID.
        """
        self.last_spawn_error = None
        for attempt in range(1, 4):
            staged = carla.Transform(
                transform.location + carla.Location(0, 0, SPAWN_OFFSET_Z * attempt),
                transform.rotation)
            response = self.client.apply_batch_sync(
                [carla.command.SpawnActor(blueprint, staged)], False)[0]
            if response.error:
                self.last_spawn_error = str(response.error)
                collision = 'collision at spawn position' in self.last_spawn_error.lower()
                if collision and attempt < 3:
                    logging.warning('CARLA NPC staging collision; retrying height for %s (attempt %d/3)',
                                    getattr(blueprint, 'id', 'unknown'), attempt)
                    continue
                logging.error('Spawn carla actor failed (%s, attempt %d). %s',
                              getattr(blueprint, 'id', 'unknown'), attempt, response.error)
                return INVALID_ACTOR_ID

            actor_id = response.actor_id
            if not hasattr(self, '_pending_cleanup_ids'):
                self._pending_cleanup_ids = set()
            self._pending_cleanup_ids.add(actor_id)
            try:
                # Do not leave births at the shared staging height until the
                # end of the SUMO birth loop. Check both RPC responses directly:
                # CARLA 0.9.15 does not propagate errors from spawn.do_after.
                results = self.client.apply_batch_sync([
                    carla.command.SetSimulatePhysics(actor_id, False),
                    carla.command.ApplyTransform(actor_id, transform)], False)
                errors = [str(item.error) for item in results if item.error]
                if len(results) != 2 or errors:
                    raise RuntimeError('NPC configuration/placement failed: ' +
                                       ('; '.join(errors) or 'incomplete batch response'))
            except Exception as error:
                self.last_spawn_error = str(error)
                try:
                    # The new ID may still be absent from the last snapshot;
                    # destroy by ID without an is_alive query.
                    cleanup = self.client.apply_batch_sync(
                        [carla.command.DestroyActor(actor_id)], False)[0]
                    if cleanup.error:
                        raise RuntimeError(str(cleanup.error))
                    self._pending_cleanup_ids.discard(actor_id)
                except Exception as cleanup_error:
                    raise RuntimeError('CARLA NPC %s: %s; rollback failed: %s' %
                                       (actor_id, error, cleanup_error)) from error
                raise RuntimeError('CARLA NPC %s: %s (rolled back)' %
                                   (actor_id, error)) from error
            self.last_spawn_error = None
            self._pending_cleanup_ids.discard(actor_id)
            return actor_id

    def destroy_actor(self, actor_id):
        """
        Destroys the given actor.
        """
        # New actors may not exist in the last completed snapshot yet. Cleanup
        # must also work when a later birth fails before the first world tick.
        response = self.client.apply_batch_sync(
            [carla.command.DestroyActor(actor_id)], False)[0]
        if response.error:
            if 'not found' in str(response.error).lower():
                getattr(self, '_pending_cleanup_ids', set()).discard(actor_id)
                return False
            raise RuntimeError('Destroy CARLA actor %s failed: %s' %
                               (actor_id, response.error))
        getattr(self, '_pending_cleanup_ids', set()).discard(actor_id)
        return True

    def synchronize_vehicle(self, vehicle_id, transform, lights=None):
        """
        Updates vehicle state.

            :param vehicle_id: id of the actor to be updated.
            :param transform: new vehicle transform (i.e., position and rotation).
            :param lights: new vehicle light state.
            :return: True if successfully updated. Otherwise, False.
        """
        vehicle = self.world.get_actor(vehicle_id)
        # is_alive reads the last tick's snapshot. A successful batch spawn
        # can already be queried by ID while still absent from that snapshot.
        # Synchronize its pose now; SimulationSynchronization checks all mirror
        # IDs against the completed CARLA tick before accepting the frame.
        if vehicle is None:
            return False

        vehicle.set_transform(transform)
        if lights is not None:
            vehicle.set_light_state(carla.VehicleLightState(lights))
        return True

    def synchronize_traffic_light(self, landmark_id, state):
        """
        Updates traffic light state.

            :param landmark_id: id of the landmark to be updated.
            :param state: new traffic light state.
            :return: True if successfully updated. Otherwise, False.
        """
        if not landmark_id in self._tls:
            logging.warning('Landmark %s not found in carla', landmark_id)
            return False

        traffic_light = self._tls[landmark_id]
        traffic_light.set_state(state)
        return True

    def tick(self):
        """
        Tick to carla simulation.
        """
        self.world.tick()
        # Update data structures for the current frame.
        current_actors = set(
            [vehicle.id for vehicle in self.world.get_actors().filter('vehicle.*')])
        self.spawned_actors = current_actors.difference(self._active_actors)
        self.destroyed_actors = self._active_actors.difference(current_actors)
        self._active_actors = current_actors
    def close(self):
        """
        Closes carla client.
        """
        errors=[]
        for actor_id in sorted(getattr(self, '_pending_cleanup_ids', set())):
            try:
                self.destroy_actor(actor_id)
            except Exception as error:
                errors.append('pending actor %s: %s' % (actor_id, error))
        try:
            for actor in self.world.get_actors():
                if actor.type_id == 'traffic.traffic_light':
                    actor.freeze(False)
        except Exception as error:
            errors.append('traffic lights: %s' % error)
        if errors:
            raise RuntimeError('CARLA cleanup failed: ' + '; '.join(errors))
