from datetime import datetime
from sqlalchemy import Column, String, Integer, Text, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from ..database import Base


class Project(Base):
    """SQLAlchemy model for creative video projects."""
    __tablename__ = "projects"

    id = Column(String(64), primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    stories = relationship("Story", back_populates="project", cascade="all, delete-orphan")


class Story(Base):
    """SQLAlchemy model for stories."""
    __tablename__ = "stories"

    id = Column(String(64), primary_key=True, index=True)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True, index=True)
    title = Column(String(255), nullable=False)
    logline = Column(Text, nullable=True)
    synopsis = Column(Text, nullable=True)
    theme = Column(String(255), nullable=True)
    tone = Column(String(100), nullable=True)
    genre = Column(String(100), default="Cinematic Drama")
    prompt = Column(Text, nullable=False)
    target_duration_minutes = Column(Integer, default=1)
    status = Column(String(50), default="analyzed")  # draft, analyzed, in_production, completed
    provider = Column(String(50), default="rule_based")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    project = relationship("Project", back_populates="stories")
    characters = relationship("Character", back_populates="story", cascade="all, delete-orphan", lazy="selectin")
    scenes = relationship("Scene", back_populates="story", cascade="all, delete-orphan", lazy="selectin", order_by="Scene.scene_number")
    movies = relationship("Movie", back_populates="story", cascade="all, delete-orphan", lazy="selectin")


class Character(Base):
    """SQLAlchemy model for characters."""
    __tablename__ = "characters"

    id = Column(String(64), primary_key=True, index=True)
    story_id = Column(String(64), ForeignKey("stories.id", ondelete="CASCADE"), nullable=True, index=True)
    name = Column(String(120), nullable=False)
    role = Column(String(100), default="Protagonist")
    description = Column(Text, nullable=True)
    personality = Column(Text, nullable=True)
    visual_prompt = Column(Text, nullable=False)
    voice_name = Column(String(100), default="Default Narrator")
    voice_id = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    story = relationship("Story", back_populates="characters")


class Scene(Base):
    """SQLAlchemy model for screenplay scenes and storyboard frames."""
    __tablename__ = "scenes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    story_id = Column(String(64), ForeignKey("stories.id", ondelete="CASCADE"), nullable=True, index=True)
    scene_number = Column(Integer, nullable=False)
    heading = Column(String(255), nullable=False)
    location = Column(String(255), nullable=True)
    time_of_day = Column(String(50), nullable=True)
    mood = Column(String(100), nullable=True)
    lighting = Column(String(255), nullable=True)
    action_description = Column(Text, nullable=False)
    visual_prompt = Column(Text, nullable=False)
    camera_movement = Column(String(100), default="Static shot")
    duration_seconds = Column(Integer, default=5)
    dialogues = Column(JSON, nullable=True)
    image_url = Column(String(500), nullable=True)
    video_url = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    story = relationship("Story", back_populates="scenes")


class Movie(Base):
    """SQLAlchemy model for rendered movie compilation jobs."""
    __tablename__ = "movies"

    id = Column(String(64), primary_key=True, index=True)
    story_id = Column(String(64), ForeignKey("stories.id", ondelete="CASCADE"), nullable=True, index=True)
    title = Column(String(255), nullable=False)
    status = Column(String(50), default="processing")  # processing, completed, failed
    progress = Column(Integer, default=0)
    video_url = Column(String(500), nullable=True)
    message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    story = relationship("Story", back_populates="movies")
